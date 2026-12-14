#include <jni.h>
#include <android/log.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <sys/mman.h>
#include <unistd.h>

#define LM_LOG_TAG "VoidInputLm"
#define LM_LOGI(...) __android_log_print(ANDROID_LOG_INFO, LM_LOG_TAG, __VA_ARGS__)
#define LM_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LM_LOG_TAG, __VA_ARGS__)

namespace {

constexpr uint32_t kFormatVersion = 1;
constexpr uint32_t kNumTables = 6;
constexpr size_t kHeaderSize = 32;
constexpr size_t kDescSize = 24;
constexpr size_t kGroupRecSize = 12;
constexpr size_t kRightRecSize = 8;

struct TableDesc {
    uint32_t groupsOffset;
    uint32_t groupCount;
    uint32_t rightsOffset;
    uint32_t rightCount;
};

struct MappedLm {
    void* mapBase = nullptr;
    size_t mapSize = 0;
    const uint8_t* data = nullptr;
    size_t dataSize = 0;
    uint32_t stringPoolOffset = 0;
    uint32_t stringPoolSize = 0;
    TableDesc tables[kNumTables]{};

    bool isLoaded() const { return data != nullptr; }

    void reset() {
        if (mapBase != nullptr && mapBase != MAP_FAILED && mapSize > 0) {
            munmap(mapBase, mapSize);
        }
        mapBase = nullptr;
        mapSize = 0;
        data = nullptr;
        dataSize = 0;
        stringPoolOffset = 0;
        stringPoolSize = 0;
        std::memset(tables, 0, sizeof(tables));
    }
};

std::shared_mutex g_lmMutex;
MappedLm g_lm;

inline uint16_t readU16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline int16_t readI16(const uint8_t* p) {
    int16_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t readU32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint64_t readU64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline int cmpUtf8Bytes(const uint8_t* a, size_t aLen, const uint8_t* b, size_t bLen) {
    const size_t minLen = aLen < bLen ? aLen : bLen;
    if (minLen > 0) {
        const int c = std::memcmp(a, b, minLen);
        if (c != 0) return c;
    }
    if (aLen < bLen) return -1;
    if (aLen > bLen) return 1;
    return 0;
}

bool validateAndParseHeader(MappedLm& lm) {
    if (lm.dataSize < kHeaderSize + kNumTables * kDescSize) {
        LM_LOGE("Binary LM too small: %zu bytes", lm.dataSize);
        return false;
    }
    const uint8_t* d = lm.data;
    if (std::memcmp(d, "VILM", 4) != 0) {
        LM_LOGE("Invalid VILM magic");
        return false;
    }
    const uint32_t version = readU32(d + 4);
    const uint32_t numTables = readU32(d + 8);
    if (version != kFormatVersion || numTables != kNumTables) {
        LM_LOGE("Unsupported VILM header: version=%u numTables=%u", version, numTables);
        return false;
    }
    lm.stringPoolOffset = readU32(d + 16);
    lm.stringPoolSize = readU32(d + 20);
    const uint64_t declaredSize = readU64(d + 24);
    if (declaredSize > lm.dataSize ||
        static_cast<uint64_t>(lm.stringPoolOffset) + lm.stringPoolSize > lm.dataSize) {
        LM_LOGE("Corrupt VILM bounds: declared=%llu dataSize=%zu pool=%u+%u",
                static_cast<unsigned long long>(declaredSize),
                lm.dataSize,
                lm.stringPoolOffset,
                lm.stringPoolSize);
        return false;
    }

    for (uint32_t ti = 0; ti < kNumTables; ++ti) {
        const uint8_t* desc = d + kHeaderSize + ti * kDescSize;
        TableDesc& td = lm.tables[ti];
        td.groupsOffset = readU32(desc);
        td.groupCount = readU32(desc + 4);
        td.rightsOffset = readU32(desc + 8);
        td.rightCount = readU32(desc + 12);

        const uint64_t groupsBytes = static_cast<uint64_t>(td.groupCount + 1) * kGroupRecSize;
        const uint64_t rightsBytes = static_cast<uint64_t>(td.rightCount) * kRightRecSize;
        if (static_cast<uint64_t>(td.groupsOffset) + groupsBytes > lm.dataSize ||
            static_cast<uint64_t>(td.rightsOffset) + rightsBytes > lm.dataSize) {
            LM_LOGE("Table %u out of bounds", ti);
            return false;
        }
    }
    return true;
}

double lookupInMappedLm(
    const MappedLm& lm,
    int32_t tableId,
    const uint8_t* leftBytes,
    size_t leftLen,
    const uint8_t* rightBytes,
    size_t rightLen
) {
    const double kMiss = std::numeric_limits<double>::quiet_NaN();
    if (!lm.isLoaded() || tableId < 0 || tableId >= static_cast<int32_t>(kNumTables)) {
        return kMiss;
    }

    const TableDesc& td = lm.tables[tableId];
    if (td.groupCount == 0) return kMiss;

    const uint8_t* pool = lm.data + lm.stringPoolOffset;
    const uint8_t* groupsBase = lm.data + td.groupsOffset;

    // 1. Binary search over sorted left groups
    uint32_t lo = 0;
    uint32_t hi = td.groupCount;
    uint32_t foundGroup = td.groupCount;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        const uint8_t* rec = groupsBase + static_cast<size_t>(mid) * kGroupRecSize;
        const uint32_t sOff = readU32(rec);
        const uint16_t sLen = readU16(rec + 4);
        if (static_cast<uint64_t>(sOff) + sLen > lm.stringPoolSize) return kMiss;
        const int cmp = cmpUtf8Bytes(pool + sOff, sLen, leftBytes, leftLen);
        if (cmp == 0) {
            foundGroup = mid;
            break;
        }
        if (cmp < 0) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (foundGroup >= td.groupCount) return kMiss;

    const uint32_t rStart = readU32(groupsBase + static_cast<size_t>(foundGroup) * kGroupRecSize + 8);
    const uint32_t rEnd = readU32(groupsBase + static_cast<size_t>(foundGroup + 1) * kGroupRecSize + 8);
    if (rStart >= rEnd || rEnd > td.rightCount) return kMiss;

    // 2. Binary search over sorted right entries within this group
    const uint8_t* rightsBase = lm.data + td.rightsOffset;
    uint32_t rLo = rStart;
    uint32_t rHi = rEnd;
    while (rLo < rHi) {
        const uint32_t mid = rLo + ((rHi - rLo) >> 1);
        const uint8_t* rec = rightsBase + static_cast<size_t>(mid) * kRightRecSize;
        const uint32_t sOff = readU32(rec);
        const uint16_t sLen = readU16(rec + 4);
        if (static_cast<uint64_t>(sOff) + sLen > lm.stringPoolSize) return kMiss;
        const int cmp = cmpUtf8Bytes(pool + sOff, sLen, rightBytes, rightLen);
        if (cmp == 0) {
            const int16_t tenths = readI16(rec + 6);
            return static_cast<double>(tenths) * 0.1;
        }
        if (cmp < 0) {
            rLo = mid + 1;
        } else {
            rHi = mid;
        }
    }
    return kMiss;
}

}  // namespace

extern "C" {

JNIEXPORT jboolean JNICALL
Java_com_voidinput_android_VoidInputLmNative_nativeLoadFromAssetFd(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jint fd,
    jlong offset,
    jlong length
) {
    if (fd < 0 || offset < 0 || length <= 0) {
        LM_LOGE("Invalid asset fd args: fd=%d offset=%lld length=%lld",
                fd, static_cast<long long>(offset), static_cast<long long>(length));
        return JNI_FALSE;
    }

    const long pageSizeRaw = sysconf(_SC_PAGESIZE);
    const uint64_t pageSize = pageSizeRaw > 0 ? static_cast<uint64_t>(pageSizeRaw) : 4096ULL;
    const uint64_t uOffset = static_cast<uint64_t>(offset);
    const uint64_t alignedOffset = (uOffset / pageSize) * pageSize;
    const size_t pageDelta = static_cast<size_t>(uOffset - alignedOffset);
    const size_t mapLen = pageDelta + static_cast<size_t>(length);

    void* mapPtr = mmap(
        nullptr,
        mapLen,
        PROT_READ,
        MAP_PRIVATE,
        fd,
        static_cast<off_t>(alignedOffset)
    );
    if (mapPtr == MAP_FAILED) {
        LM_LOGE("mmap failed for voidinput-lm.bin (len=%zu)", mapLen);
        return JNI_FALSE;
    }

    madvise(mapPtr, mapLen, MADV_RANDOM);

    MappedLm nextLm;
    nextLm.mapBase = mapPtr;
    nextLm.mapSize = mapLen;
    nextLm.data = static_cast<const uint8_t*>(mapPtr) + pageDelta;
    nextLm.dataSize = static_cast<size_t>(length);

    if (!validateAndParseHeader(nextLm)) {
        nextLm.reset();
        return JNI_FALSE;
    }

    {
        std::unique_lock<std::shared_mutex> lock(g_lmMutex);
        g_lm.reset();
        g_lm = nextLm;
    }

    LM_LOGI("Zero-copy mmap loaded voidinput-lm.bin (%zu bytes, pageSize=%llu): "
            "T0=%u/%u T1=%u/%u T2=%u/%u T3=%u/%u T4=%u/%u T5=%u/%u",
            nextLm.dataSize,
            static_cast<unsigned long long>(pageSize),
            nextLm.tables[0].groupCount, nextLm.tables[0].rightCount,
            nextLm.tables[1].groupCount, nextLm.tables[1].rightCount,
            nextLm.tables[2].groupCount, nextLm.tables[2].rightCount,
            nextLm.tables[3].groupCount, nextLm.tables[3].rightCount,
            nextLm.tables[4].groupCount, nextLm.tables[4].rightCount,
            nextLm.tables[5].groupCount, nextLm.tables[5].rightCount);
    return JNI_TRUE;
}

JNIEXPORT jdouble JNICALL
Java_com_voidinput_android_VoidInputLmNative_nativeLookup(
    JNIEnv* env,
    jobject /*thiz*/,
    jint tableId,
    jstring jLeft,
    jstring jRight
) {
    const double kMiss = std::numeric_limits<double>::quiet_NaN();
    if (jLeft == nullptr) return kMiss;

    const jsize leftLen = env->GetStringUTFLength(jLeft);
    const char* leftChars = env->GetStringUTFChars(jLeft, nullptr);
    if (leftChars == nullptr) return kMiss;

    const jsize rightLen = jRight != nullptr ? env->GetStringUTFLength(jRight) : 0;
    const char* rightChars = (jRight != nullptr && rightLen > 0)
                                 ? env->GetStringUTFChars(jRight, nullptr)
                                 : nullptr;

    double result = kMiss;
    {
        std::shared_lock<std::shared_mutex> lock(g_lmMutex);
        result = lookupInMappedLm(
            g_lm,
            tableId,
            reinterpret_cast<const uint8_t*>(leftChars),
            static_cast<size_t>(leftLen),
            reinterpret_cast<const uint8_t*>(rightChars != nullptr ? rightChars : ""),
            static_cast<size_t>(rightLen)
        );
    }

    if (rightChars != nullptr) {
        env->ReleaseStringUTFChars(jRight, rightChars);
    }
    env->ReleaseStringUTFChars(jLeft, leftChars);
    return result;
}

JNIEXPORT jintArray JNICALL
Java_com_voidinput_android_VoidInputLmNative_nativeGetTableSizes(
    JNIEnv* env,
    jobject /*thiz*/
) {
    jint sizes[kNumTables]{0, 0, 0, 0, 0, 0};
    {
        std::shared_lock<std::shared_mutex> lock(g_lmMutex);
        if (g_lm.isLoaded()) {
            for (uint32_t i = 0; i < kNumTables; ++i) {
                sizes[i] = static_cast<jint>(g_lm.tables[i].groupCount);
            }
        }
    }
    jintArray out = env->NewIntArray(static_cast<jsize>(kNumTables));
    if (out != nullptr) {
        env->SetIntArrayRegion(out, 0, static_cast<jsize>(kNumTables), sizes);
    }
    return out;
}

JNIEXPORT void JNICALL
Java_com_voidinput_android_VoidInputLmNative_nativeClose(
    JNIEnv* /*env*/,
    jobject /*thiz*/
) {
    std::unique_lock<std::shared_mutex> lock(g_lmMutex);
    g_lm.reset();
}

}  // extern "C"
