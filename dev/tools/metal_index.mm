// Compiles every unit in an SMSB0001 Metal source bundle on the local GPU to
// verify clean MSL 4.0 compilation and appends an exact function->unit index
// (upgrading the file to SMSB0002) so MetalBackend can compile units lazily.
// Caches per-unit function lists by source SHA-256 in <bundle>.idx-cache/ so
// incremental kernel rebuilds re-verify only modified units.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <dispatch/dispatch.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr char kMagicV1[8] = {'S', 'M', 'S', 'B', '0', '0', '0', '1'};
constexpr char kMagicV2[8] = {'S', 'M', 'S', 'B', '0', '0', '0', '2'};

struct Unit {
    std::string name;
    std::string source;
};

struct FuncEntry {
    std::string name;
    uint32_t unitIndex = 0;
};

template <typename T>
bool readVal(const std::vector<uint8_t> &buf, size_t &off, T &out) {
    if (off + sizeof(T) > buf.size()) return false;
    std::memcpy(&out, buf.data() + off, sizeof(T));
    off += sizeof(T);
    return true;
}

template <typename T>
void writeVal(std::ofstream &out, T val) {
    out.write(reinterpret_cast<const char *>(&val), sizeof(T));
}

std::string sha256Hex(const std::string &s) {
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(s.data(), static_cast<CC_LONG>(s.size()), digest);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(CC_SHA256_DIGEST_LENGTH * 2);
    for (unsigned char b : digest) {
        out.push_back(kHex[(b >> 4) & 0xF]);
        out.push_back(kHex[b & 0xF]);
    }
    return out;
}

bool loadCachedFuncs(const std::filesystem::path &file, std::vector<std::string> &out) {
    std::ifstream in(file);
    if (!in) return false;
    std::string line;
    out.clear();
    while (std::getline(in, line)) {
        if (!line.empty()) out.push_back(line);
    }
    return !out.empty();
}

void saveCachedFuncs(const std::filesystem::path &file, const std::vector<std::string> &funcs) {
    std::error_code ec;
    std::filesystem::create_directories(file.parent_path(), ec);
    std::ofstream out(file, std::ios::trunc);
    for (const std::string &fn : funcs) out << fn << '\n';
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <bundle.metallib> [--jobs N]\n", argv[0]);
        return 2;
    }
    const std::string path = argv[1];
    size_t maxJobs = 8;
    for (int i = 2; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--jobs") == 0) {
            maxJobs = std::max<size_t>(1, std::strtoul(argv[i + 1], nullptr, 10));
        }
    }

    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        std::fprintf(stderr, "metal-index: unable to open %s\n", path.c_str());
        return 1;
    }
    const std::streamsize sz = in.tellg();
    in.seekg(0);
    std::vector<uint8_t> data(static_cast<size_t>(sz));
    if (!in.read(reinterpret_cast<char *>(data.data()), sz)) {
        std::fprintf(stderr, "metal-index: unable to read %s\n", path.c_str());
        return 1;
    }
    if (data.size() < 16 ||
        (std::memcmp(data.data(), kMagicV1, 8) != 0 && std::memcmp(data.data(), kMagicV2, 8) != 0)) {
        std::fprintf(stderr, "metal-index: %s is not an SMSB bundle\n", path.c_str());
        return 1;
    }

    size_t off = 8;
    uint32_t unitCount = 0, flags = 0;
    if (!readVal(data, off, unitCount) || !readVal(data, off, flags)) {
        std::fprintf(stderr, "metal-index: truncated header\n");
        return 1;
    }
    std::vector<Unit> units(unitCount);
    for (uint32_t i = 0; i < unitCount; ++i) {
        uint32_t nameLen = 0, srcLen = 0;
        if (!readVal(data, off, nameLen) || !readVal(data, off, srcLen) ||
            off + nameLen + srcLen > data.size()) {
            std::fprintf(stderr, "metal-index: truncated unit %u\n", i);
            return 1;
        }
        units[i].name.assign(reinterpret_cast<const char *>(data.data() + off), nameLen);
        off += nameLen;
        units[i].source.assign(reinterpret_cast<const char *>(data.data() + off), srcLen);
        off += srcLen;
    }

    const std::filesystem::path cacheDir = std::filesystem::path(path).parent_path() / ".metal-index-cache";
    std::vector<std::filesystem::path> cacheFiles(unitCount);
    std::vector<std::vector<std::string>> unitFuncs(unitCount);
    std::vector<uint32_t> toCompile;
    for (uint32_t i = 0; i < unitCount; ++i) {
        cacheFiles[i] = cacheDir / (sha256Hex(units[i].source) + ".fns");
        if (!loadCachedFuncs(cacheFiles[i], unitFuncs[i])) {
            toCompile.push_back(i);
        }
    }

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!toCompile.empty() && !device) {
            std::fprintf(stderr, "metal-index: no Metal device available\n");
            return 1;
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::string> errors(unitCount);
        std::atomic<uint32_t> nextPos{0};
        std::atomic<uint32_t> failedCount{0};

        if (!toCompile.empty()) {
            std::atomic<uint32_t> *nextPtr = &nextPos;
            std::atomic<uint32_t> *failedPtr = &failedCount;
            const Unit *unitsPtr = units.data();
            const uint32_t *listPtr = toCompile.data();
            const size_t listSize = toCompile.size();
            const std::filesystem::path *cachePtr = cacheFiles.data();
            std::vector<std::string> *unitFuncsPtr = unitFuncs.data();
            std::string *errorsPtr = errors.data();

            const size_t workers = std::min<size_t>(maxJobs, listSize);
            dispatch_apply(workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t) {
                for (;;) {
                    const uint32_t pos = nextPtr->fetch_add(1);
                    if (pos >= listSize) break;
                    const uint32_t idx = listPtr[pos];
                    @autoreleasepool {
                        MTLCompileOptions *opts = [MTLCompileOptions new];
                        opts.languageVersion = static_cast<MTLLanguageVersion>((4 << 16) | 0);
                        opts.optimizationLevel = MTLLibraryOptimizationLevelDefault;
                        NSString *src = [[NSString alloc] initWithBytes:unitsPtr[idx].source.data()
                                                                 length:unitsPtr[idx].source.size()
                                                               encoding:NSUTF8StringEncoding];
                        NSError *err = nil;
                        id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
                        if (!lib) {
                            errorsPtr[idx] = err ? err.localizedDescription.UTF8String : "unknown Metal compile error";
                            failedPtr->fetch_add(1);
                        } else {
                            for (NSString *fn in lib.functionNames) {
                                unitFuncsPtr[idx].emplace_back(fn.UTF8String);
                            }
                            saveCachedFuncs(cachePtr[idx], unitFuncsPtr[idx]);
                        }
                    }
                }
            });
        }

        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (failedCount.load() > 0) {
            for (uint32_t i = 0; i < unitCount; ++i) {
                if (!errors[i].empty()) {
                    std::fprintf(stderr, "FAIL [%s]:\n%s\n", units[i].name.c_str(), errors[i].c_str());
                }
            }
            std::fprintf(stderr, "metal-index: %u/%zu unit(s) failed to compile (%.2f s)\n",
                         failedCount.load(), toCompile.size(), secs);
            return 1;
        }

        std::vector<FuncEntry> index;
        for (uint32_t i = 0; i < unitCount; ++i) {
            for (const std::string &fn : unitFuncs[i]) {
                index.push_back({fn, i});
            }
        }

        const std::string tmpPath = path + ".tmp";
        std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
        if (!out) {
            std::fprintf(stderr, "metal-index: unable to write %s\n", tmpPath.c_str());
            return 1;
        }
        out.write(kMagicV2, 8);
        writeVal(out, unitCount);
        writeVal(out, flags);
        for (const Unit &u : units) {
            writeVal(out, static_cast<uint32_t>(u.name.size()));
            writeVal(out, static_cast<uint32_t>(u.source.size()));
            out.write(u.name.data(), static_cast<std::streamsize>(u.name.size()));
            out.write(u.source.data(), static_cast<std::streamsize>(u.source.size()));
        }
        writeVal(out, static_cast<uint32_t>(index.size()));
        for (const FuncEntry &e : index) {
            writeVal(out, static_cast<uint32_t>(e.name.size()));
            writeVal(out, e.unitIndex);
            out.write(e.name.data(), static_cast<std::streamsize>(e.name.size()));
        }
        out.close();
        if (!out) {
            std::fprintf(stderr, "metal-index: write failed for %s\n", tmpPath.c_str());
            return 1;
        }
        if (std::rename(tmpPath.c_str(), path.c_str()) != 0) {
            std::fprintf(stderr, "metal-index: rename failed\n");
            return 1;
        }
        std::printf("Indexed %u Metal unit(s) (%zu compiled, %u cached, %zu kernel functions) in %.2f s -> %s\n",
                    unitCount, toCompile.size(), unitCount - static_cast<uint32_t>(toCompile.size()),
                    index.size(), secs, path.c_str());
    }
    return 0;
}
