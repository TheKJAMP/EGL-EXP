// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2016 The University of North Carolina at Chapel Hill
// SPDX-License-Identifier: Apache-2.0


#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

#include <boost/container/static_vector.hpp>

#include "common/alignment.h"
#include "common/common_types.h"
#include "common/swap.h"
#include <ranges>
#include "video_core/textures/astc.h"
#include "video_core/textures/workers.h"

class InputBitStream {
public:
    constexpr explicit InputBitStream(std::span<const u8> data, size_t start_offset = 0)
        : cur_byte{data.data()}, total_bits{data.size()}, next_bit{start_offset % 8} {}

    constexpr size_t GetBitsRead() const {
        return bits_read;
    }

    constexpr bool ReadBit() {
        if (bits_read >= total_bits * 8) {
            return 0;
        }
        const bool bit = ((*cur_byte >> next_bit) & 1) != 0;
        ++next_bit;
        while (next_bit >= 8) {
            next_bit -= 8;
            ++cur_byte;
        }
        ++bits_read;
        return bit;
    }

    constexpr u32 ReadBits(std::size_t nBits) {
        u32 ret = 0;
        for (std::size_t i = 0; i < nBits; ++i) {
            ret |= (ReadBit() & 1) << i;
        }
        return ret;
    }

    template <std::size_t nBits>
    constexpr u32 ReadBits() {
        u32 ret = 0;
        for (std::size_t i = 0; i < nBits; ++i) {
            ret |= (ReadBit() & 1) << i;
        }
        return ret;
    }

private:
    const u8* cur_byte;
    size_t total_bits = 0;
    size_t next_bit = 0;
    size_t bits_read = 0;
};

class OutputBitStream {
public:
    constexpr explicit OutputBitStream(u8* ptr, std::size_t bits = 0, std::size_t start_offset = 0)
        : cur_byte{ptr}, num_bits{bits}, next_bit{start_offset % 8} {}

    constexpr std::size_t GetBitsWritten() const {
        return bits_written;
    }

    constexpr void WriteBitsR(u32 val, u32 nBits) {
        for (u32 i = 0; i < nBits; i++) {
            WriteBit((val >> (nBits - i - 1)) & 1);
        }
    }

    constexpr void WriteBits(u32 val, u32 nBits) {
        for (u32 i = 0; i < nBits; i++) {
            WriteBit((val >> i) & 1);
        }
    }

private:
    constexpr void WriteBit(bool b) {
        if (bits_written >= num_bits) {
            return;
        }

        const u32 mask = 1 << next_bit++;

        *cur_byte &= static_cast<u8>(~mask);

        if (b)
            *cur_byte |= static_cast<u8>(mask);

        if (next_bit >= 8) {
            cur_byte += 1;
            next_bit = 0;
        }
    }

    u8* cur_byte;
    std::size_t num_bits;
    std::size_t bits_written = 0;
    std::size_t next_bit = 0;
};

template <typename IntType>
class Bits {
public:
    explicit Bits(const IntType& v) : m_Bits(v) {}

    Bits(const Bits&) = delete;
    Bits& operator=(const Bits&) = delete;

    u8 operator[](u32 bitPos) const {
        return static_cast<u8>((m_Bits >> bitPos) & 1);
    }

    IntType operator()(u32 start, u32 end) const {
        if (start == end) {
            return (*this)[start];
        } else if (start > end) {
            u32 t = start;
            start = end;
            end = t;
        }

        u64 mask = (1 << (end - start + 1)) - 1;
        return (m_Bits >> start) & static_cast<IntType>(mask);
    }

private:
    const IntType& m_Bits;
};

enum class IntegerEncoding { JustBits, Quint, Trit };

struct IntegerEncodedValue {
    constexpr IntegerEncodedValue() = default;

    constexpr IntegerEncodedValue(IntegerEncoding encoding_, u32 num_bits_)
        : encoding{encoding_}, num_bits{num_bits_} {}

    constexpr bool MatchesEncoding(const IntegerEncodedValue& other) const {
        return encoding == other.encoding && num_bits == other.num_bits;
    }

    u32 GetBitLength(u32 num_vals) const {
        u32 total_bits = num_bits * num_vals;
        if (encoding == IntegerEncoding::Trit) {
            total_bits += (num_vals * 8 + 4) / 5;
        } else if (encoding == IntegerEncoding::Quint) {
            total_bits += (num_vals * 7 + 2) / 3;
        }
        return total_bits;
    }

    IntegerEncoding encoding{};
    u32 num_bits = 0;
    u32 bit_value = 0;
    union {
        u32 quint_value = 0;
        u32 trit_value;
    };
};

static constexpr IntegerEncodedValue CreateEncoding(u32 mav_value) {
    while (mav_value > 0) {
        u32 check = mav_value + 1;

        if (!(check & (check - 1))) {
            return IntegerEncodedValue(IntegerEncoding::JustBits, std::popcount(mav_value));
        }

        if ((check % 3 == 0) && !((check / 3) & ((check / 3) - 1))) {
            return IntegerEncodedValue(IntegerEncoding::Trit, std::popcount(check / 3 - 1));
        }

        if ((check % 5 == 0) && !((check / 5) & ((check / 5) - 1))) {
            return IntegerEncodedValue(IntegerEncoding::Quint, std::popcount(check / 5 - 1));
        }

        mav_value--;
    }
    return IntegerEncodedValue(IntegerEncoding::JustBits, 0);
}

static constexpr std::array<IntegerEncodedValue, 256> MakeEncodedValues() {
    std::array<IntegerEncodedValue, 256> encodings{};
    for (std::size_t i = 0; i < encodings.size(); ++i) {
        encodings[i] = CreateEncoding(static_cast<u32>(i));
    }
    return encodings;
}

static constexpr std::array<IntegerEncodedValue, 256> ASTC_ENCODINGS_VALUES = MakeEncodedValues();

namespace Tegra::Texture::ASTC {
using IntegerEncodedVector = boost::container::static_vector<
    IntegerEncodedValue, 256,
    boost::container::static_vector_options<
        boost::container::inplace_alignment<alignof(IntegerEncodedValue)>,
        boost::container::throw_on_overflow<false>>::type>;

static void DecodeTritBlock(InputBitStream& bits, IntegerEncodedVector& result, u32 nBitsPerValue) {
    std::array<u32, 5> m;
    std::array<u32, 5> t;
    u32 T;

    m[0] = bits.ReadBits(nBitsPerValue);
    T = bits.ReadBits<2>();
    m[1] = bits.ReadBits(nBitsPerValue);
    T |= bits.ReadBits<2>() << 2;
    m[2] = bits.ReadBits(nBitsPerValue);
    T |= bits.ReadBit() << 4;
    m[3] = bits.ReadBits(nBitsPerValue);
    T |= bits.ReadBits<2>() << 5;
    m[4] = bits.ReadBits(nBitsPerValue);
    T |= bits.ReadBit() << 7;

    u32 C = 0;

    Bits<u32> Tb(T);
    if (Tb(2, 4) == 7) {
        C = (Tb(5, 7) << 2) | Tb(0, 1);
        t[4] = t[3] = 2;
    } else {
        C = Tb(0, 4);
        if (Tb(5, 6) == 3) {
            t[4] = 2;
            t[3] = Tb[7];
        } else {
            t[4] = Tb[7];
            t[3] = Tb(5, 6);
        }
    }

    Bits<u32> Cb(C);
    if (Cb(0, 1) == 3) {
        t[2] = 2;
        t[1] = Cb[4];
        t[0] = (Cb[3] << 1) | (Cb[2] & ~Cb[3]);
    } else if (Cb(2, 3) == 3) {
        t[2] = 2;
        t[1] = 2;
        t[0] = Cb(0, 1);
    } else {
        t[2] = Cb[4];
        t[1] = Cb(2, 3);
        t[0] = (Cb[1] << 1) | (Cb[0] & ~Cb[1]);
    }

    for (std::size_t i = 0; i < 5; ++i) {
        IntegerEncodedValue& val = result.emplace_back(IntegerEncoding::Trit, nBitsPerValue);
        val.bit_value = m[i];
        val.trit_value = t[i];
    }
}

static void DecodeQuintBlock(InputBitStream& bits, IntegerEncodedVector& result,
                             u32 nBitsPerValue) {
    u32 m[3];
    u32 q[3];
    u32 Q;

    m[0] = bits.ReadBits(nBitsPerValue);
    Q = bits.ReadBits<3>();
    m[1] = bits.ReadBits(nBitsPerValue);
    Q |= bits.ReadBits<2>() << 3;
    m[2] = bits.ReadBits(nBitsPerValue);
    Q |= bits.ReadBits<2>() << 5;

    Bits<u32> Qb(Q);
    if (Qb(1, 2) == 3 && Qb(5, 6) == 0) {
        q[0] = q[1] = 4;
        q[2] = (Qb[0] << 2) | ((Qb[4] & ~Qb[0]) << 1) | (Qb[3] & ~Qb[0]);
    } else {
        u32 C = 0;
        if (Qb(1, 2) == 3) {
            q[2] = 4;
            C = (Qb(3, 4) << 3) | ((~Qb(5, 6) & 3) << 1) | Qb[0];
        } else {
            q[2] = Qb(5, 6);
            C = Qb(0, 4);
        }

        Bits<u32> Cb(C);
        if (Cb(0, 2) == 5) {
            q[1] = 4;
            q[0] = Cb(3, 4);
        } else {
            q[1] = Cb(3, 4);
            q[0] = Cb(0, 2);
        }
    }

    for (std::size_t i = 0; i < 3; ++i) {
        IntegerEncodedValue& val = result.emplace_back(IntegerEncoding::Quint, nBitsPerValue);
        val.bit_value = m[i];
        val.quint_value = q[i];
    }
}

static void DecodeIntegerSequence(IntegerEncodedVector& result, InputBitStream& bits, u32 maxRange,
                                  u32 nValues) {
    IntegerEncodedValue val = ASTC_ENCODINGS_VALUES[maxRange];

    u32 nValsDecoded = 0;
    while (nValsDecoded < nValues) {
        switch (val.encoding) {
        case IntegerEncoding::Quint:
            DecodeQuintBlock(bits, result, val.num_bits);
            nValsDecoded += 3;
            break;

        case IntegerEncoding::Trit:
            DecodeTritBlock(bits, result, val.num_bits);
            nValsDecoded += 5;
            break;

        case IntegerEncoding::JustBits:
            val.bit_value = bits.ReadBits(val.num_bits);
            result.push_back(val);
            nValsDecoded++;
            break;
        }
    }
}

struct TexelWeightParams {
    u32 m_Width = 0;
    u32 m_Height = 0;
    bool m_bDualPlane = false;
    u32 m_MaxWeight = 0;
    bool m_bError = false;
    bool m_bVoidExtentLDR = false;
    bool m_bVoidExtentHDR = false;

    u32 GetPackedBitSize() const {
        u32 nIdxs = m_Height * m_Width;
        if (m_bDualPlane) {
            nIdxs *= 2;
        }

        return ASTC_ENCODINGS_VALUES[m_MaxWeight].GetBitLength(nIdxs);
    }

    u32 GetNumWeightValues() const {
        u32 ret = m_Width * m_Height;
        if (m_bDualPlane) {
            ret *= 2;
        }
        return ret;
    }
};

static TexelWeightParams DecodeBlockInfo(InputBitStream& strm) {
    TexelWeightParams params;

    u16 modeBits = static_cast<u16>(strm.ReadBits<11>());

    if ((modeBits & 0x01FF) == 0x1FC) {
        if (modeBits & 0x200) {
            params.m_bVoidExtentHDR = true;
        } else {
            params.m_bVoidExtentLDR = true;
        }

        if (!(modeBits & 0x400) || !strm.ReadBit()) {
            params.m_bError = true;
        }

        return params;
    }

    if ((modeBits & 0xF) == 0) {
        params.m_bError = true;
        return params;
    }

    if ((modeBits & 0x3) == 0 && (modeBits & 0x1C0) == 0x1C0) {
        params.m_bError = true;
        return params;
    }

    u32 layout = 0;

    if ((modeBits & 0x1) || (modeBits & 0x2)) {
        if (modeBits & 0x8) {
            if (modeBits & 0x4) {
                if (modeBits & 0x100) {
                    layout = 4;
                } else {
                    layout = 3;
                }
            } else {
                layout = 2;
            }
        } else {
            if (modeBits & 0x4) {
                layout = 1;
            } else {
                layout = 0;
            }
        }
    } else {
        if (modeBits & 0x100) {
            if (modeBits & 0x80) {
                assert((modeBits & 0x40) == 0U);
                if (modeBits & 0x20) {
                    layout = 8;
                } else {
                    layout = 7;
                }
            } else {
                layout = 9;
            }
        } else {
            if (modeBits & 0x80) {
                layout = 6;
            } else {
                layout = 5;
            }
        }
    }

    assert(layout < 10);

    u32 R = !!(modeBits & 0x10);
    if (layout < 5) {
        R |= (modeBits & 0x3) << 1;
    } else {
        R |= (modeBits & 0xC) >> 1;
    }
    assert(2 <= R && R <= 7);

    switch (layout) {
    case 0: {
        u32 A = (modeBits >> 5) & 0x3;
        u32 B = (modeBits >> 7) & 0x3;
        params.m_Width = B + 4;
        params.m_Height = A + 2;
        break;
    }

    case 1: {
        u32 A = (modeBits >> 5) & 0x3;
        u32 B = (modeBits >> 7) & 0x3;
        params.m_Width = B + 8;
        params.m_Height = A + 2;
        break;
    }

    case 2: {
        u32 A = (modeBits >> 5) & 0x3;
        u32 B = (modeBits >> 7) & 0x3;
        params.m_Width = A + 2;
        params.m_Height = B + 8;
        break;
    }

    case 3: {
        u32 A = (modeBits >> 5) & 0x3;
        u32 B = (modeBits >> 7) & 0x1;
        params.m_Width = A + 2;
        params.m_Height = B + 6;
        break;
    }

    case 4: {
        u32 A = (modeBits >> 5) & 0x3;
        u32 B = (modeBits >> 7) & 0x1;
        params.m_Width = B + 2;
        params.m_Height = A + 2;
        break;
    }

    case 5: {
        u32 A = (modeBits >> 5) & 0x3;
        params.m_Width = 12;
        params.m_Height = A + 2;
        break;
    }

    case 6: {
        u32 A = (modeBits >> 5) & 0x3;
        params.m_Width = A + 2;
        params.m_Height = 12;
        break;
    }

    case 7: {
        params.m_Width = 6;
        params.m_Height = 10;
        break;
    }

    case 8: {
        params.m_Width = 10;
        params.m_Height = 6;
        break;
    }

    case 9: {
        u32 A = (modeBits >> 5) & 0x3;
        u32 B = (modeBits >> 9) & 0x3;
        params.m_Width = A + 6;
        params.m_Height = B + 6;
        break;
    }

    default:
        assert(false && "Don't know this layout...");
        params.m_bError = true;
        break;
    }

    bool D = (layout != 9) && (modeBits & 0x400);
    bool H = (layout != 9) && (modeBits & 0x200);

    if (H) {
        const u32 maxWeights[6] = {9, 11, 15, 19, 23, 31};
        params.m_MaxWeight = maxWeights[R - 2];
    } else {
        const u32 maxWeights[6] = {1, 2, 3, 4, 5, 7};
        params.m_MaxWeight = maxWeights[R - 2];
    }

    params.m_bDualPlane = D;

    return params;
}

template <typename IntType>
static constexpr IntType Replicate(IntType val, u32 num_bits, u32 to_bit) {
    if (num_bits == 0 || to_bit == 0) {
        return 0;
    }
    const IntType v = val & static_cast<IntType>((1 << num_bits) - 1);
    IntType res = v;
    u32 reslen = num_bits;
    while (reslen < to_bit) {
        u32 comp = 0;
        if (num_bits > to_bit - reslen) {
            u32 newshift = to_bit - reslen;
            comp = num_bits - newshift;
            num_bits = newshift;
        }
        res = static_cast<IntType>(res << num_bits);
        res = static_cast<IntType>(res | (v >> comp));
        reslen += num_bits;
    }
    return res;
}

static constexpr std::size_t NumReplicateEntries(u32 num_bits) {
    return std::size_t(1) << num_bits;
}

template <typename IntType, u32 num_bits, u32 to_bit>
static constexpr auto MakeReplicateTable() {
    std::array<IntType, NumReplicateEntries(num_bits)> table{};
    for (IntType value = 0; value < static_cast<IntType>(std::size(table)); ++value) {
        table[value] = Replicate(value, num_bits, to_bit);
    }
    return table;
}

static constexpr auto REPLICATE_BYTE_TO_16_TABLE = MakeReplicateTable<u32, 8, 16>();
static constexpr u32 ReplicateByteTo16(std::size_t value) {
    return REPLICATE_BYTE_TO_16_TABLE[value];
}

static constexpr auto REPLICATE_BIT_TO_7_TABLE = MakeReplicateTable<u32, 1, 7>();
static constexpr u32 ReplicateBitTo7(std::size_t value) {
    return REPLICATE_BIT_TO_7_TABLE[value];
}

static constexpr auto REPLICATE_BIT_TO_9_TABLE = MakeReplicateTable<u32, 1, 9>();
static constexpr u32 ReplicateBitTo9(std::size_t value) {
    return REPLICATE_BIT_TO_9_TABLE[value];
}

static constexpr auto REPLICATE_1_BIT_TO_8_TABLE = MakeReplicateTable<u32, 1, 8>();
static constexpr auto REPLICATE_2_BIT_TO_8_TABLE = MakeReplicateTable<u32, 2, 8>();
static constexpr auto REPLICATE_3_BIT_TO_8_TABLE = MakeReplicateTable<u32, 3, 8>();
static constexpr auto REPLICATE_4_BIT_TO_8_TABLE = MakeReplicateTable<u32, 4, 8>();
static constexpr auto REPLICATE_5_BIT_TO_8_TABLE = MakeReplicateTable<u32, 5, 8>();
static constexpr auto REPLICATE_6_BIT_TO_8_TABLE = MakeReplicateTable<u32, 6, 8>();
static constexpr auto REPLICATE_7_BIT_TO_8_TABLE = MakeReplicateTable<u32, 7, 8>();
static constexpr auto REPLICATE_8_BIT_TO_8_TABLE = MakeReplicateTable<u32, 8, 8>();
static constexpr u32 FastReplicateTo8(u32 value, u32 num_bits) {
    switch (num_bits) {
    case 1:
        return REPLICATE_1_BIT_TO_8_TABLE[value];
    case 2:
        return REPLICATE_2_BIT_TO_8_TABLE[value];
    case 3:
        return REPLICATE_3_BIT_TO_8_TABLE[value];
    case 4:
        return REPLICATE_4_BIT_TO_8_TABLE[value];
    case 5:
        return REPLICATE_5_BIT_TO_8_TABLE[value];
    case 6:
        return REPLICATE_6_BIT_TO_8_TABLE[value];
    case 7:
        return REPLICATE_7_BIT_TO_8_TABLE[value];
    case 8:
        return REPLICATE_8_BIT_TO_8_TABLE[value];
    default:
        return Replicate(value, num_bits, 8);
    }
}

static constexpr auto REPLICATE_1_BIT_TO_6_TABLE = MakeReplicateTable<u32, 1, 6>();
static constexpr auto REPLICATE_2_BIT_TO_6_TABLE = MakeReplicateTable<u32, 2, 6>();
static constexpr auto REPLICATE_3_BIT_TO_6_TABLE = MakeReplicateTable<u32, 3, 6>();
static constexpr auto REPLICATE_4_BIT_TO_6_TABLE = MakeReplicateTable<u32, 4, 6>();
static constexpr auto REPLICATE_5_BIT_TO_6_TABLE = MakeReplicateTable<u32, 5, 6>();
static constexpr u32 FastReplicateTo6(u32 value, u32 num_bits) {
    switch (num_bits) {
    case 1:
        return REPLICATE_1_BIT_TO_6_TABLE[value];
    case 2:
        return REPLICATE_2_BIT_TO_6_TABLE[value];
    case 3:
        return REPLICATE_3_BIT_TO_6_TABLE[value];
    case 4:
        return REPLICATE_4_BIT_TO_6_TABLE[value];
    case 5:
        return REPLICATE_5_BIT_TO_6_TABLE[value];
    default:
        return Replicate(value, num_bits, 6);
    }
}

class Pixel {
protected:
    using ChannelType = s16;
    u8 m_BitDepth[4] = {8, 8, 8, 8};
    s16 color[4] = {};

public:
    Pixel() = default;
    Pixel(u32 a, u32 r, u32 g, u32 b, u32 bitDepth = 8)
        : m_BitDepth{u8(bitDepth), u8(bitDepth), u8(bitDepth), u8(bitDepth)},
          color{static_cast<ChannelType>(a), static_cast<ChannelType>(r),
                static_cast<ChannelType>(g), static_cast<ChannelType>(b)} {}

    void ChangeBitDepth() {
        for (u32 i = 0; i < 4; i++) {
            Component(i) = ChangeBitDepth(Component(i), m_BitDepth[i]);
            m_BitDepth[i] = 8;
        }
    }

    template <typename IntType>
    static float ConvertChannelToFloat(IntType channel, u8 bitDepth) {
        float denominator = static_cast<float>((1 << bitDepth) - 1);
        return static_cast<float>(channel) / denominator;
    }

    static ChannelType ChangeBitDepth(Pixel::ChannelType val, u8 oldDepth) {
        assert(oldDepth <= 8);

        if (oldDepth == 8) {
            return val;
        } else if (oldDepth == 0) {
            return static_cast<ChannelType>((1 << 8) - 1);
        } else if (8 > oldDepth) {
            return static_cast<ChannelType>(FastReplicateTo8(static_cast<u32>(val), oldDepth));
        } else {
            const u8 bitsWasted = static_cast<u8>(oldDepth - 8);
            u16 v = static_cast<u16>(val);
            v = static_cast<u16>((v + (1 << (bitsWasted - 1))) >> bitsWasted);
            v = ::std::min<u16>(::std::max<u16>(0, v), static_cast<u16>((1 << 8) - 1));
            return static_cast<u8>(v);
        }

        assert(false && "We shouldn't get here.");
        return 0;
    }

    const ChannelType& A() const {
        return color[0];
    }
    ChannelType& A() {
        return color[0];
    }
    const ChannelType& R() const {
        return color[1];
    }
    ChannelType& R() {
        return color[1];
    }
    const ChannelType& G() const {
        return color[2];
    }
    ChannelType& G() {
        return color[2];
    }
    const ChannelType& B() const {
        return color[3];
    }
    ChannelType& B() {
        return color[3];
    }
    const ChannelType& Component(u32 idx) const {
        return color[idx];
    }
    ChannelType& Component(u32 idx) {
        return color[idx];
    }

    void GetBitDepth(u8 (&outDepth)[4]) const {
        for (s32 i = 0; i < 4; i++) {
            outDepth[i] = m_BitDepth[i];
        }
    }

    u32 Pack() const {
        Pixel eightBit(*this);
        eightBit.ChangeBitDepth();

        u32 r = 0;
        r |= eightBit.A();
        r <<= 8;
        r |= eightBit.B();
        r <<= 8;
        r |= eightBit.G();
        r <<= 8;
        r |= eightBit.R();
        return r;
    }

    void ClampByte() {
        for (u32 i = 0; i < 4; i++) {
            color[i] = (color[i] < 0) ? 0 : ((color[i] > 255) ? 255 : color[i]);
        }
    }

    void MakeOpaque() {
        A() = 255;
    }
};

static bool DecodeColorValues(u32* out, std::span<u8> data, const u32* modes, const u32 nPartitions,
                              const u32 nBitsForColorData) {
    u32 nValues = 0;
    for (u32 i = 0; i < nPartitions; i++) {
        nValues += ((modes[i] >> 2) + 1) << 1;
    }
    if (nValues > 18 || ASTC_ENCODINGS_VALUES[5].GetBitLength(nValues) > nBitsForColorData) {
        return false;
    }

    u32 range = 256;
    while (--range > 0) {
        IntegerEncodedValue val = ASTC_ENCODINGS_VALUES[range];
        u32 bitLength = val.GetBitLength(nValues);
        if (bitLength <= nBitsForColorData) {
            while (--range > 0) {
                IntegerEncodedValue newval = ASTC_ENCODINGS_VALUES[range];
                if (!newval.MatchesEncoding(val)) {
                    break;
                }
            }

            range++;
            break;
        }
    }

    IntegerEncodedVector decodedColorValues;

    InputBitStream colorStream(data, 0);
    DecodeIntegerSequence(decodedColorValues, colorStream, range, nValues);

    u32 outIdx = 0;
    for (auto itr = decodedColorValues.begin(); itr != decodedColorValues.end(); ++itr) {
        if (outIdx >= nValues) {
            break;
        }

        const IntegerEncodedValue& val = *itr;
        u32 bitlen = val.num_bits;
        u32 bitval = val.bit_value;

        assert(bitlen >= 1);

        u32 A = 0, B = 0, C = 0, D = 0;
        A = ReplicateBitTo9(bitval & 1);

        switch (val.encoding) {
        case IntegerEncoding::JustBits:
            out[outIdx++] = FastReplicateTo8(bitval, bitlen);
            break;

        case IntegerEncoding::Trit: {

            D = val.trit_value;

            switch (bitlen) {
            case 1: {
                C = 204;
            } break;

            case 2: {
                C = 93;
                u32 b = (bitval >> 1) & 1;
                B = (b << 8) | (b << 4) | (b << 2) | (b << 1);
            } break;

            case 3: {
                C = 44;
                u32 cb = (bitval >> 1) & 3;
                B = (cb << 7) | (cb << 2) | cb;
            } break;

            case 4: {
                C = 22;
                u32 dcb = (bitval >> 1) & 7;
                B = (dcb << 6) | dcb;
            } break;

            case 5: {
                C = 11;
                u32 edcb = (bitval >> 1) & 0xF;
                B = (edcb << 5) | (edcb >> 2);
            } break;

            case 6: {
                C = 5;
                u32 fedcb = (bitval >> 1) & 0x1F;
                B = (fedcb << 4) | (fedcb >> 4);
            } break;

            default:
                assert(false && "Unsupported trit encoding for color values!");
                break;
            }
        }
        break;

        case IntegerEncoding::Quint: {

            D = val.quint_value;

            switch (bitlen) {
            case 1: {
                C = 113;
            } break;

            case 2: {
                C = 54;
                u32 b = (bitval >> 1) & 1;
                B = (b << 8) | (b << 3) | (b << 2);
            } break;

            case 3: {
                C = 26;
                u32 cb = (bitval >> 1) & 3;
                B = (cb << 7) | (cb << 1) | (cb >> 1);
            } break;

            case 4: {
                C = 13;
                u32 dcb = (bitval >> 1) & 7;
                B = (dcb << 6) | (dcb >> 1);
            } break;

            case 5: {
                C = 6;
                u32 edcb = (bitval >> 1) & 0xF;
                B = (edcb << 5) | (edcb >> 3);
            } break;

            default:
                assert(false && "Unsupported quint encoding for color values!");
                break;
            }
        }
        break;
        }

        if (val.encoding != IntegerEncoding::JustBits) {
            u32 T = D * C + B;
            T ^= A;
            T = (A & 0x80) | (T >> 2);
            out[outIdx++] = T;
        }
    }

    for (u32 i = 0; i < nValues; i++) {
        assert(out[i] <= 255);
    }
    return true;
}

static u32 UnquantizeTexelWeight(const IntegerEncodedValue& val) {
    u32 bitval = val.bit_value;
    u32 bitlen = val.num_bits;

    u32 A = ReplicateBitTo7(bitval & 1);
    u32 B = 0, C = 0, D = 0;

    u32 result = 0;
    switch (val.encoding) {
    case IntegerEncoding::JustBits:
        result = FastReplicateTo6(bitval, bitlen);
        break;

    case IntegerEncoding::Trit: {
        D = val.trit_value;
        assert(D < 3);

        switch (bitlen) {
        case 0: {
            u32 results[3] = {0, 32, 63};
            result = results[D];
        } break;

        case 1: {
            C = 50;
        } break;

        case 2: {
            C = 23;
            u32 b = (bitval >> 1) & 1;
            B = (b << 6) | (b << 2) | b;
        } break;

        case 3: {
            C = 11;
            u32 cb = (bitval >> 1) & 3;
            B = (cb << 5) | cb;
        } break;

        default:
            assert(false && "Invalid trit encoding for texel weight");
            break;
        }
    } break;

    case IntegerEncoding::Quint: {
        D = val.quint_value;
        assert(D < 5);

        switch (bitlen) {
        case 0: {
            u32 results[5] = {0, 16, 32, 47, 63};
            result = results[D];
        } break;

        case 1: {
            C = 28;
        } break;

        case 2: {
            C = 13;
            u32 b = (bitval >> 1) & 1;
            B = (b << 6) | (b << 1);
        } break;

        default:
            assert(false && "Invalid quint encoding for texel weight");
            break;
        }
    } break;
    }

    if (val.encoding != IntegerEncoding::JustBits && bitlen > 0) {
        result = D * C + B;
        result ^= A;
        result = (A & 0x20) | (result >> 2);
    }

    assert(result < 64);

    if (result > 32) {
        result += 1;
    }

    return result;
}

static void UnquantizeTexelWeights(u32 out[2][144], const IntegerEncodedVector& weights,
                                   const TexelWeightParams& params, const u32 blockWidth,
                                   const u32 blockHeight) {
    u32 weightIdx = 0;
    u32 unquantized[2][144];

    for (auto itr = weights.begin(); itr != weights.end(); ++itr) {
        unquantized[0][weightIdx] = UnquantizeTexelWeight(*itr);

        if (params.m_bDualPlane) {
            ++itr;
            unquantized[1][weightIdx] = UnquantizeTexelWeight(*itr);
            if (itr == weights.end()) {
                break;
            }
        }

        if (++weightIdx >= (params.m_Width * params.m_Height))
            break;
    }

    u32 Ds = (1024 + (blockWidth / 2)) / (blockWidth - 1);
    u32 Dt = (1024 + (blockHeight / 2)) / (blockHeight - 1);

    const u32 kPlaneScale = params.m_bDualPlane ? 2U : 1U;
    for (u32 plane = 0; plane < kPlaneScale; plane++)
        for (u32 t = 0; t < blockHeight; t++)
            for (u32 s = 0; s < blockWidth; s++) {
                u32 cs = Ds * s;
                u32 ct = Dt * t;

                u32 gs = (cs * (params.m_Width - 1) + 32) >> 6;
                u32 gt = (ct * (params.m_Height - 1) + 32) >> 6;

                u32 js = gs >> 4;
                u32 fs = gs & 0xF;

                u32 jt = gt >> 4;
                u32 ft = gt & 0x0F;

                u32 w11 = (fs * ft + 8) >> 4;
                u32 w10 = ft - w11;
                u32 w01 = fs - w11;
                u32 w00 = 16 - fs - ft + w11;

                u32 v0 = js + jt * params.m_Width;

#define FIND_TEXEL(tidx, bidx)                                                                     \
    u32 p##bidx = 0;                                                                               \
    do {                                                                                           \
        if ((tidx) < (params.m_Width * params.m_Height)) {                                         \
            p##bidx = unquantized[plane][(tidx)];                                                  \
        }                                                                                          \
    } while (0)

                FIND_TEXEL(v0, 00);
                FIND_TEXEL(v0 + 1, 01);
                FIND_TEXEL(v0 + params.m_Width, 10);
                FIND_TEXEL(v0 + params.m_Width + 1, 11);

#undef FIND_TEXEL

                out[plane][t * blockWidth + s] =
                    (p00 * w00 + p01 * w01 + p10 * w10 + p11 * w11 + 8) >> 4;
            }
}

static inline void BitTransferSigned(int& a, int& b) {
    b >>= 1;
    b |= a & 0x80;
    a >>= 1;
    a &= 0x3F;
    if (a & 0x20)
        a -= 0x40;
}

static inline Pixel BlueContract(s32 a, s32 r, s32 g, s32 b) {
    return Pixel(static_cast<s16>(a), static_cast<s16>((r + b) >> 1),
                 static_cast<s16>((g + b) >> 1), static_cast<s16>(b));
}

static inline u32 hash52(u32 p) {
    p ^= p >> 15;
    p -= p << 17;
    p += p << 7;
    p += p << 4;
    p ^= p >> 5;
    p += p << 16;
    p ^= p >> 7;
    p ^= p >> 3;
    p ^= p << 6;
    p ^= p >> 17;
    return p;
}

static u32 SelectPartition(s32 seed, s32 x, s32 y, s32 z, s32 partitionCount, s32 smallBlock) {
    if (1 == partitionCount)
        return 0;

    if (smallBlock) {
        x <<= 1;
        y <<= 1;
        z <<= 1;
    }

    seed += (partitionCount - 1) * 1024;

    u32 rnum = hash52(static_cast<u32>(seed));
    u8 seed1 = static_cast<u8>(rnum & 0xF);
    u8 seed2 = static_cast<u8>((rnum >> 4) & 0xF);
    u8 seed3 = static_cast<u8>((rnum >> 8) & 0xF);
    u8 seed4 = static_cast<u8>((rnum >> 12) & 0xF);
    u8 seed5 = static_cast<u8>((rnum >> 16) & 0xF);
    u8 seed6 = static_cast<u8>((rnum >> 20) & 0xF);
    u8 seed7 = static_cast<u8>((rnum >> 24) & 0xF);
    u8 seed8 = static_cast<u8>((rnum >> 28) & 0xF);
    u8 seed9 = static_cast<u8>((rnum >> 18) & 0xF);
    u8 seed10 = static_cast<u8>((rnum >> 22) & 0xF);
    u8 seed11 = static_cast<u8>((rnum >> 26) & 0xF);
    u8 seed12 = static_cast<u8>(((rnum >> 30) | (rnum << 2)) & 0xF);

    seed1 = static_cast<u8>(seed1 * seed1);
    seed2 = static_cast<u8>(seed2 * seed2);
    seed3 = static_cast<u8>(seed3 * seed3);
    seed4 = static_cast<u8>(seed4 * seed4);
    seed5 = static_cast<u8>(seed5 * seed5);
    seed6 = static_cast<u8>(seed6 * seed6);
    seed7 = static_cast<u8>(seed7 * seed7);
    seed8 = static_cast<u8>(seed8 * seed8);
    seed9 = static_cast<u8>(seed9 * seed9);
    seed10 = static_cast<u8>(seed10 * seed10);
    seed11 = static_cast<u8>(seed11 * seed11);
    seed12 = static_cast<u8>(seed12 * seed12);

    s32 sh1, sh2, sh3;
    if (seed & 1) {
        sh1 = (seed & 2) ? 4 : 5;
        sh2 = (partitionCount == 3) ? 6 : 5;
    } else {
        sh1 = (partitionCount == 3) ? 6 : 5;
        sh2 = (seed & 2) ? 4 : 5;
    }
    sh3 = (seed & 0x10) ? sh1 : sh2;

    seed1 = static_cast<u8>(seed1 >> sh1);
    seed2 = static_cast<u8>(seed2 >> sh2);
    seed3 = static_cast<u8>(seed3 >> sh1);
    seed4 = static_cast<u8>(seed4 >> sh2);
    seed5 = static_cast<u8>(seed5 >> sh1);
    seed6 = static_cast<u8>(seed6 >> sh2);
    seed7 = static_cast<u8>(seed7 >> sh1);
    seed8 = static_cast<u8>(seed8 >> sh2);
    seed9 = static_cast<u8>(seed9 >> sh3);
    seed10 = static_cast<u8>(seed10 >> sh3);
    seed11 = static_cast<u8>(seed11 >> sh3);
    seed12 = static_cast<u8>(seed12 >> sh3);

    s32 a = seed1 * x + seed2 * y + seed11 * z + (rnum >> 14);
    s32 b = seed3 * x + seed4 * y + seed12 * z + (rnum >> 10);
    s32 c = seed5 * x + seed6 * y + seed9 * z + (rnum >> 6);
    s32 d = seed7 * x + seed8 * y + seed10 * z + (rnum >> 2);

    a &= 0x3F;
    b &= 0x3F;
    c &= 0x3F;
    d &= 0x3F;

    if (partitionCount < 4)
        d = 0;
    if (partitionCount < 3)
        c = 0;

    if (a >= b && a >= c && a >= d)
        return 0;
    else if (b >= c && b >= d)
        return 1;
    else if (c >= d)
        return 2;
    return 3;
}

static inline u32 Select2DPartition(s32 seed, s32 x, s32 y, s32 partitionCount, s32 smallBlock) {
    return SelectPartition(seed, x, y, 0, partitionCount, smallBlock);
}

static constexpr bool IsHDRColorEndpointMode(u32 cem) {
    switch (cem) {
    case 2:
    case 3:
    case 7:
    case 11:
    case 14:
    case 15:
        return true;
    default:
        return false;
    }
}

static constexpr s32 SignExtend(s32 value, u32 nbits) {
    const s32 sign_bit = 1 << (nbits - 1);
    return (value ^ sign_bit) - sign_bit;
}

struct HDREndpointRGB {
    s32 r0, g0, b0;
    s32 r1, g1, b1;
};

static void DecodeHDREndpointMode7(u32 v0, u32 v1, u32 v2, u32 v3, s32& r0, s32& g0, s32& b0,
                                    s32& r1, s32& g1, s32& b1) {
    const u32 modeval = ((v0 & 0xC0) >> 6) | ((v1 & 0x80) >> 5) | ((v2 & 0x80) >> 4);

    u32 majcomp;
    u32 mode;
    if ((modeval & 0xC) != 0xC) {
        majcomp = modeval >> 2;
        mode = modeval & 3;
    } else if (modeval != 0xF) {
        majcomp = modeval & 3;
        mode = 4;
    } else {
        majcomp = 0;
        mode = 5;
    }

    s32 red = static_cast<s32>(v0 & 0x3f);
    s32 green = static_cast<s32>(v1 & 0x1f);
    s32 blue = static_cast<s32>(v2 & 0x1f);
    s32 scale = static_cast<s32>(v3 & 0x1f);

    const u32 x0 = (v1 >> 6) & 1;
    const u32 x1 = (v1 >> 5) & 1;
    const u32 x2 = (v2 >> 6) & 1;
    const u32 x3 = (v2 >> 5) & 1;
    const u32 x4 = (v3 >> 7) & 1;
    const u32 x5 = (v3 >> 6) & 1;
    const u32 x6 = (v3 >> 5) & 1;

    const u32 ohm = 1u << mode;
    if (ohm & 0x30)
        green |= static_cast<s32>(x0 << 6);
    if (ohm & 0x3A)
        green |= static_cast<s32>(x1 << 5);
    if (ohm & 0x30)
        blue |= static_cast<s32>(x2 << 6);
    if (ohm & 0x3A)
        blue |= static_cast<s32>(x3 << 5);
    if (ohm & 0x3D)
        scale |= static_cast<s32>(x6 << 5);
    if (ohm & 0x2D)
        scale |= static_cast<s32>(x5 << 6);
    if (ohm & 0x04)
        scale |= static_cast<s32>(x4 << 7);
    if (ohm & 0x3B)
        red |= static_cast<s32>(x4 << 6);
    if (ohm & 0x04)
        red |= static_cast<s32>(x3 << 6);
    if (ohm & 0x10)
        red |= static_cast<s32>(x5 << 7);
    if (ohm & 0x0F)
        red |= static_cast<s32>(x2 << 7);
    if (ohm & 0x05)
        red |= static_cast<s32>(x1 << 8);
    if (ohm & 0x0A)
        red |= static_cast<s32>(x0 << 8);
    if (ohm & 0x05)
        red |= static_cast<s32>(x0 << 9);
    if (ohm & 0x02)
        red |= static_cast<s32>(x6 << 9);
    if (ohm & 0x01)
        red |= static_cast<s32>(x3 << 10);
    if (ohm & 0x02)
        red |= static_cast<s32>(x5 << 10);

    static constexpr int shamts[6] = {1, 1, 2, 3, 4, 5};
    const s32 shamt = shamts[mode];
    red <<= shamt;
    green <<= shamt;
    blue <<= shamt;
    scale <<= shamt;

    if (mode != 5) {
        green = red - green;
        blue = red - blue;
    }

    if (majcomp == 1)
        std::swap(red, green);
    if (majcomp == 2)
        std::swap(red, blue);

    r1 = std::clamp(red, 0, 0xFFF);
    g1 = std::clamp(green, 0, 0xFFF);
    b1 = std::clamp(blue, 0, 0xFFF);

    r0 = std::clamp(red - scale, 0, 0xFFF);
    g0 = std::clamp(green - scale, 0, 0xFFF);
    b0 = std::clamp(blue - scale, 0, 0xFFF);
}

static HDREndpointRGB DecodeHDREndpointMode11(u32 v0, u32 v1, u32 v2, u32 v3, u32 v4, u32 v5) {
    const u32 majcomp = ((v4 & 0x80) >> 7) | ((v5 & 0x80) >> 6);
    if (majcomp == 3) {
        HDREndpointRGB result;
        result.r0 = static_cast<s32>(v0 << 4);
        result.g0 = static_cast<s32>(v2 << 4);
        result.b0 = static_cast<s32>((v4 & 0x7f) << 5);
        result.r1 = static_cast<s32>(v1 << 4);
        result.g1 = static_cast<s32>(v3 << 4);
        result.b1 = static_cast<s32>((v5 & 0x7f) << 5);
        return result;
    }

    const u32 mode = ((v1 & 0x80) >> 7) | ((v2 & 0x80) >> 6) | ((v3 & 0x80) >> 5);
    s32 va = static_cast<s32>(v0 | ((v1 & 0x40) << 2));
    s32 vb0 = static_cast<s32>(v2 & 0x3f);
    s32 vb1 = static_cast<s32>(v3 & 0x3f);
    s32 vc = static_cast<s32>(v1 & 0x3f);
    s32 vd0 = static_cast<s32>(v4 & 0x7f);
    s32 vd1 = static_cast<s32>(v5 & 0x7f);

    static constexpr int dbitstab[8] = {7, 6, 7, 6, 5, 6, 5, 6};
    vd0 = SignExtend(vd0, dbitstab[mode]);
    vd1 = SignExtend(vd1, dbitstab[mode]);

    const u32 x0 = (v2 >> 6) & 1;
    const u32 x1 = (v3 >> 6) & 1;
    const u32 x2 = (v4 >> 6) & 1;
    const u32 x3 = (v5 >> 6) & 1;
    const u32 x4 = (v4 >> 5) & 1;
    const u32 x5 = (v5 >> 5) & 1;

    const u32 ohm = 1u << mode;
    if (ohm & 0xA4)
        va |= static_cast<s32>(x0 << 9);
    if (ohm & 0x08)
        va |= static_cast<s32>(x2 << 9);
    if (ohm & 0x50)
        va |= static_cast<s32>(x4 << 9);
    if (ohm & 0x50)
        va |= static_cast<s32>(x5 << 10);
    if (ohm & 0xA0)
        va |= static_cast<s32>(x1 << 10);
    if (ohm & 0xC0)
        va |= static_cast<s32>(x2 << 11);
    if (ohm & 0x04)
        vc |= static_cast<s32>(x1 << 6);
    if (ohm & 0xE8)
        vc |= static_cast<s32>(x3 << 6);
    if (ohm & 0x20)
        vc |= static_cast<s32>(x2 << 7);
    if (ohm & 0x5B)
        vb0 |= static_cast<s32>(x0 << 6);
    if (ohm & 0x5B)
        vb1 |= static_cast<s32>(x1 << 6);
    if (ohm & 0x12)
        vb0 |= static_cast<s32>(x2 << 7);
    if (ohm & 0x12)
        vb1 |= static_cast<s32>(x3 << 7);

    const s32 shamt = (static_cast<s32>(mode) >> 1) ^ 3;
    va <<= shamt;
    vb0 <<= shamt;
    vb1 <<= shamt;
    vc <<= shamt;
    vd0 <<= shamt;
    vd1 <<= shamt;

    HDREndpointRGB result;
    result.r1 = std::clamp(va, 0, 0xFFF);
    result.g1 = std::clamp(va - vb0, 0, 0xFFF);
    result.b1 = std::clamp(va - vb1, 0, 0xFFF);

    result.r0 = std::clamp(va - vc, 0, 0xFFF);
    result.g0 = std::clamp(va - vb0 - vc - vd0, 0, 0xFFF);
    result.b0 = std::clamp(va - vb1 - vc - vd1, 0, 0xFFF);

    if (majcomp == 1) {
        std::swap(result.r0, result.g0);
        std::swap(result.r1, result.g1);
    } else if (majcomp == 2) {
        std::swap(result.r0, result.b0);
        std::swap(result.r1, result.b1);
    }
    return result;
}

static void ComputeEndpoints(Pixel& ep1, Pixel& ep2, const u32*& colorValues,
                             u32 colorEndpointMode) {
#define READ_UINT_VALUES(N)                                                                        \
    u32 v[N];                                                                                      \
    for (u32 i = 0; i < N; i++) {                                                                  \
        v[i] = *(colorValues++);                                                                   \
    }

#define READ_INT_VALUES(N)                                                                         \
    s32 v[N];                                                                                      \
    for (u32 i = 0; i < N; i++) {                                                                  \
        v[i] = static_cast<int>(*(colorValues++));                                                 \
    }

    switch (colorEndpointMode) {
    case 0: {
        READ_UINT_VALUES(2)
        ep1 = Pixel(0xFF, v[0], v[0], v[0]);
        ep2 = Pixel(0xFF, v[1], v[1], v[1]);
    } break;

    case 1: {
        READ_UINT_VALUES(2)
        u32 L0 = (v[0] >> 2) | (v[1] & 0xC0);
        u32 L1 = (std::min)(L0 + (v[1] & 0x3F), 0xFFU);
        ep1 = Pixel(0xFF, L0, L0, L0);
        ep2 = Pixel(0xFF, L1, L1, L1);
    } break;

    case 4: {
        READ_UINT_VALUES(4)
        ep1 = Pixel(v[2], v[0], v[0], v[0]);
        ep2 = Pixel(v[3], v[1], v[1], v[1]);
    } break;

    case 5: {
        READ_INT_VALUES(4)
        BitTransferSigned(v[1], v[0]);
        BitTransferSigned(v[3], v[2]);
        ep1 = Pixel(v[2], v[0], v[0], v[0]);
        ep2 = Pixel(v[2] + v[3], v[0] + v[1], v[0] + v[1], v[0] + v[1]);
        ep1.ClampByte();
        ep2.ClampByte();
    } break;

    case 6: {
        READ_UINT_VALUES(4)
        ep1 = Pixel(0xFF, v[0] * v[3] >> 8, v[1] * v[3] >> 8, v[2] * v[3] >> 8);
        ep2 = Pixel(0xFF, v[0], v[1], v[2]);
    } break;

    case 8: {
        READ_UINT_VALUES(6)
        if (v[1] + v[3] + v[5] >= v[0] + v[2] + v[4]) {
            ep1 = Pixel(0xFF, v[0], v[2], v[4]);
            ep2 = Pixel(0xFF, v[1], v[3], v[5]);
        } else {
            ep1 = BlueContract(0xFF, v[1], v[3], v[5]);
            ep2 = BlueContract(0xFF, v[0], v[2], v[4]);
        }
    } break;

    case 9: {
        READ_INT_VALUES(6)
        BitTransferSigned(v[1], v[0]);
        BitTransferSigned(v[3], v[2]);
        BitTransferSigned(v[5], v[4]);
        if (v[1] + v[3] + v[5] >= 0) {
            ep1 = Pixel(0xFF, v[0], v[2], v[4]);
            ep2 = Pixel(0xFF, v[0] + v[1], v[2] + v[3], v[4] + v[5]);
        } else {
            ep1 = BlueContract(0xFF, v[0] + v[1], v[2] + v[3], v[4] + v[5]);
            ep2 = BlueContract(0xFF, v[0], v[2], v[4]);
        }
        ep1.ClampByte();
        ep2.ClampByte();
    } break;

    case 10: {
        READ_UINT_VALUES(6)
        ep1 = Pixel(v[4], v[0] * v[3] >> 8, v[1] * v[3] >> 8, v[2] * v[3] >> 8);
        ep2 = Pixel(v[5], v[0], v[1], v[2]);
    } break;

    case 12: {
        READ_UINT_VALUES(8)
        if (v[1] + v[3] + v[5] >= v[0] + v[2] + v[4]) {
            ep1 = Pixel(v[6], v[0], v[2], v[4]);
            ep2 = Pixel(v[7], v[1], v[3], v[5]);
        } else {
            ep1 = BlueContract(v[7], v[1], v[3], v[5]);
            ep2 = BlueContract(v[6], v[0], v[2], v[4]);
        }
    } break;

    case 13: {
        READ_INT_VALUES(8)
        BitTransferSigned(v[1], v[0]);
        BitTransferSigned(v[3], v[2]);
        BitTransferSigned(v[5], v[4]);
        BitTransferSigned(v[7], v[6]);
        if (v[1] + v[3] + v[5] >= 0) {
            ep1 = Pixel(v[6], v[0], v[2], v[4]);
            ep2 = Pixel(v[7] + v[6], v[0] + v[1], v[2] + v[3], v[4] + v[5]);
        } else {
            ep1 = BlueContract(v[6] + v[7], v[0] + v[1], v[2] + v[3], v[4] + v[5]);
            ep2 = BlueContract(v[6], v[0], v[2], v[4]);
        }
        ep1.ClampByte();
        ep2.ClampByte();
    } break;

    case 2: {
        READ_UINT_VALUES(2)
        u32 y0, y1;
        if (v[1] >= v[0]) {
            y0 = v[0] << 4;
            y1 = v[1] << 4;
        } else {
            y0 = (v[1] << 4) + 8;
            y1 = (v[0] << 4) - 8;
        }
        ep1 = Pixel(0x780, y0, y0, y0);
        ep2 = Pixel(0x780, y1, y1, y1);
    } break;

    case 3: {
        READ_UINT_VALUES(2)
        u32 y0, d;
        if (v[0] & 0x80) {
            y0 = ((v[1] & 0xE0) << 4) | ((v[0] & 0x7F) << 2);
            d = (v[1] & 0x1F) << 2;
        } else {
            y0 = ((v[1] & 0xF0) << 4) | ((v[0] & 0x7F) << 1);
            d = (v[1] & 0x0F) << 1;
        }
        const u32 y1 = (std::min)(y0 + d, 0xFFFU);
        ep1 = Pixel(0x780, y0, y0, y0);
        ep2 = Pixel(0x780, y1, y1, y1);
    } break;

    case 7: {
        READ_UINT_VALUES(4)
        s32 r0, g0, b0, r1, g1, b1;
        DecodeHDREndpointMode7(v[0], v[1], v[2], v[3], r0, g0, b0, r1, g1, b1);
        ep1 = Pixel(0x780, r0, g0, b0);
        ep2 = Pixel(0x780, r1, g1, b1);
    } break;

    case 11: {
        READ_UINT_VALUES(6)
        const HDREndpointRGB rgb = DecodeHDREndpointMode11(v[0], v[1], v[2], v[3], v[4], v[5]);
        ep1 = Pixel(0x780, rgb.r0, rgb.g0, rgb.b0);
        ep2 = Pixel(0x780, rgb.r1, rgb.g1, rgb.b1);
    } break;

    case 14: {
        READ_UINT_VALUES(8)
        const HDREndpointRGB rgb = DecodeHDREndpointMode11(v[0], v[1], v[2], v[3], v[4], v[5]);
        ep1 = Pixel(v[6], rgb.r0, rgb.g0, rgb.b0);
        ep2 = Pixel(v[7], rgb.r1, rgb.g1, rgb.b1);
    } break;

    case 15: {
        READ_UINT_VALUES(8)
        const HDREndpointRGB rgb = DecodeHDREndpointMode11(v[0], v[1], v[2], v[3], v[4], v[5]);
        const u32 mode = ((v[6] >> 7) & 1) | ((v[7] >> 6) & 2);
        s32 a6 = static_cast<s32>(v[6] & 0x7F);
        s32 a7 = static_cast<s32>(v[7] & 0x7F);
        s32 alpha0, alpha1;
        if (mode == 3) {
            alpha0 = a6 << 5;
            alpha1 = a7 << 5;
        } else {
            a6 |= (a7 << (mode + 1)) & 0x780;
            a7 &= (0x3F >> mode);
            a7 ^= 0x20 >> mode;
            a7 -= 0x20 >> mode;
            a6 <<= (4 - mode);
            a7 <<= (4 - mode);
            a7 += a6;
            alpha0 = a6;
            alpha1 = std::clamp(a7, 0, 0xFFF);
        }
        ep1 = Pixel(alpha0, rgb.r0, rgb.g0, rgb.b0);
        ep2 = Pixel(alpha1, rgb.r1, rgb.g1, rgb.b1);
    } break;

    default:
        assert(false && "Unsupported color endpoint mode");
        break;
    }

#undef READ_UINT_VALUES
#undef READ_INT_VALUES
}

static void FillVoidExtentLDR(InputBitStream& strm, std::span<u32> outBuf, u32 blockWidth,
                              u32 blockHeight) {
    u16 r = static_cast<u16>(strm.ReadBits<16>());
    u16 g = static_cast<u16>(strm.ReadBits<16>());
    u16 b = static_cast<u16>(strm.ReadBits<16>());
    u16 a = static_cast<u16>(strm.ReadBits<16>());

    u32 rgba = (r >> 8) | (g & 0xFF00) | (static_cast<u32>(b) & 0xFF00) << 8 |
               (static_cast<u32>(a) & 0xFF00) << 16;

    for (u32 j = 0; j < blockHeight; j++) {
        for (u32 i = 0; i < blockWidth; i++) {
            outBuf[j * blockWidth + i] = rgba;
        }
    }
}

static void FillError(std::span<const u8, 16> block, std::span<u32> outBuf,
                      u32 blockWidth, u32 blockHeight) {
    const bool empty = std::ranges::all_of(block, [](u8 byte) { return byte == 0; });
    std::ranges::fill(outBuf.first(blockWidth * blockHeight), empty ? 0u : 0xffff00ffu);
}

static constexpr bool ValidVoidExtent(u32 low_s, u32 high_s, u32 low_t, u32 high_t) {
    return (low_s & high_s & low_t & high_t) == 0x1fff || (low_s < high_s && low_t < high_t);
}

static void DecompressBlock(std::span<const u8, 16> inBuf, const u32 blockWidth,
                            const u32 blockHeight, std::span<u32, 12 * 12> outBuf, bool srgb) {
    InputBitStream strm(inBuf);
    TexelWeightParams weightParams = DecodeBlockInfo(strm);

    if (weightParams.m_bError) {
        FillError(inBuf, outBuf, blockWidth, blockHeight);
        return;
    }

    if (weightParams.m_bVoidExtentLDR) {
        const u32 low_s = strm.ReadBits<13>();
        const u32 high_s = strm.ReadBits<13>();
        const u32 low_t = strm.ReadBits<13>();
        const u32 high_t = strm.ReadBits<13>();
        if (!ValidVoidExtent(low_s, high_s, low_t, high_t)) {
            FillError(inBuf, outBuf, blockWidth, blockHeight);
            return;
        }
        FillVoidExtentLDR(strm, outBuf, blockWidth, blockHeight);
        return;
    }

    if (weightParams.m_bVoidExtentHDR) {
        FillError(inBuf, outBuf, blockWidth, blockHeight);
        return;
    }

    if (weightParams.m_Width > blockWidth) {
        FillError(inBuf, outBuf, blockWidth, blockHeight);
        return;
    }

    if (weightParams.m_Height > blockHeight) {
        FillError(inBuf, outBuf, blockWidth, blockHeight);
        return;
    }

    if (weightParams.GetNumWeightValues() > 64) {
        FillError(inBuf, outBuf, blockWidth, blockHeight);
        return;
    }

    u32 nPartitions = strm.ReadBits<2>() + 1;
    assert(nPartitions <= 4);

    if (nPartitions == 4 && weightParams.m_bDualPlane) {
        FillError(inBuf, outBuf, blockWidth, blockHeight);
        return;
    }


    u32 planeIdx{UINT32_MAX};
    u32 partitionIndex{};
    u32 colorEndpointMode[4] = {0, 0, 0, 0};

    u8 colorEndpointData[16];
    memset(colorEndpointData, 0, sizeof(colorEndpointData));
    OutputBitStream colorEndpointStream(colorEndpointData, 16 * 8, 0);

    u32 baseCEM = 0;
    if (nPartitions == 1) {
        colorEndpointMode[0] = strm.ReadBits<4>();
        partitionIndex = 0;
    } else {
        partitionIndex = strm.ReadBits<10>();
        baseCEM = strm.ReadBits<6>();
    }
    u32 baseMode = (baseCEM & 3);

    u32 nWeightBits = weightParams.GetPackedBitSize();
    if (nWeightBits < 24 || nWeightBits > 96) {
        FillError(inBuf, outBuf, blockWidth, blockHeight);
        return;
    }
    s32 remainingBits = 128 - nWeightBits - static_cast<int>(strm.GetBitsRead());

    u32 extraCEMbits = 0;
    if (baseMode) {
        switch (nPartitions) {
        case 2:
            extraCEMbits += 2;
            break;
        case 3:
            extraCEMbits += 5;
            break;
        case 4:
            extraCEMbits += 8;
            break;
        default:
            assert(false);
            break;
        }
    }
    remainingBits -= extraCEMbits;

    u32 planeSelectorBits = 0;
    if (weightParams.m_bDualPlane) {
        planeSelectorBits = 2;
    }
    remainingBits -= planeSelectorBits;
    if (remainingBits < 0) {
        FillError(inBuf, outBuf, blockWidth, blockHeight);
        return;
    }

    u32 colorDataBits = remainingBits;
    while (remainingBits > 0) {
        u32 nb = (std::min)(remainingBits, 8);
        u32 b = strm.ReadBits(nb);
        colorEndpointStream.WriteBits(b, nb);
        remainingBits -= 8;
    }

    planeIdx = strm.ReadBits(planeSelectorBits);

    if (baseMode) {
        u32 extraCEM = strm.ReadBits(extraCEMbits);
        u32 CEM = (extraCEM << 6) | baseCEM;
        CEM >>= 2;

        bool C[4] = {0};
        for (u32 i = 0; i < nPartitions; i++) {
            C[i] = CEM & 1;
            CEM >>= 1;
        }

        u8 M[4] = {0};
        for (u32 i = 0; i < nPartitions; i++) {
            M[i] = CEM & 3;
            CEM >>= 2;
            assert(M[i] <= 3);
        }

        for (u32 i = 0; i < nPartitions; i++) {
            colorEndpointMode[i] = baseMode;
            if (!(C[i]))
                colorEndpointMode[i] -= 1;
            colorEndpointMode[i] <<= 2;
            colorEndpointMode[i] |= M[i];
        }
    } else if (nPartitions > 1) {
        u32 CEM = baseCEM >> 2;
        for (u32 i = 0; i < nPartitions; i++) {
            colorEndpointMode[i] = CEM;
        }
    }

    for (u32 i = 0; i < nPartitions; i++) {
        assert(colorEndpointMode[i] < 16);
    }
    assert(strm.GetBitsRead() + weightParams.GetPackedBitSize() == 128);

    u32 colorValues[32];
    if (!DecodeColorValues(colorValues, colorEndpointData, colorEndpointMode, nPartitions,
                           colorDataBits)) {
        FillError(inBuf, outBuf, blockWidth, blockHeight);
        return;
    }

    Pixel endpoints[4][2];
    const u32* colorValuesPtr = colorValues;
    for (u32 i = 0; i < nPartitions; i++) {
        ComputeEndpoints(endpoints[i][0], endpoints[i][1], colorValuesPtr, colorEndpointMode[i]);
    }

    std::array<u8, 16> texelWeightData;
    std::ranges::copy(inBuf, texelWeightData.begin());

    for (u32 i = 0; i < 8; i++) {
#define REVERSE_BYTE(b) (((b)*0x80200802ULL) & 0x0884422110ULL) * 0x0101010101ULL >> 32
        u8 a = static_cast<u8>(REVERSE_BYTE(texelWeightData[i]));
        u8 b = static_cast<u8>(REVERSE_BYTE(texelWeightData[15 - i]));
#undef REVERSE_BYTE

        texelWeightData[i] = b;
        texelWeightData[15 - i] = a;
    }

    const u32 clearByteStart = (weightParams.GetPackedBitSize() >> 3) + 1;
    if (clearByteStart > 0 && clearByteStart <= texelWeightData.size()) {
        texelWeightData[clearByteStart - 1] &=
            static_cast<u8>((1 << (weightParams.GetPackedBitSize() % 8)) - 1);
        std::memset(texelWeightData.data() + clearByteStart, 0,
                    (std::min)(16U - clearByteStart, 16U));
    }

    IntegerEncodedVector texelWeightValues;

    InputBitStream weightStream(texelWeightData);

    DecodeIntegerSequence(texelWeightValues, weightStream, weightParams.m_MaxWeight,
                          weightParams.GetNumWeightValues());

    u32 weights[2][144];
    UnquantizeTexelWeights(weights, texelWeightValues, weightParams, blockWidth, blockHeight);

    for (u32 j = 0; j < blockHeight; j++)
        for (u32 i = 0; i < blockWidth; i++) {
            u32 partition = Select2DPartition(partitionIndex, i, j, nPartitions,
                                              (blockHeight * blockWidth) < 32);
            assert(partition < nPartitions);
            if (IsHDRColorEndpointMode(colorEndpointMode[partition])) {
                outBuf[j * blockWidth + i] = 0xffff00ff;
                continue;
            }

            Pixel p;
            for (u32 c = 0; c < 4; c++) {
                u32 C0 = endpoints[partition][0].Component(c);
                u32 C1 = endpoints[partition][1].Component(c);

                u32 plane = 0;
                if (weightParams.m_bDualPlane && (((planeIdx + 1) & 3) == c)) {
                    plane = 1;
                }
                u32 weight = weights[plane][j * blockWidth + i];

                C0 = srgb ? (C0 << 8) | 0x80 : ReplicateByteTo16(C0);
                C1 = srgb ? (C1 << 8) | 0x80 : ReplicateByteTo16(C1);
                const u32 interpolated = (C0 * (64 - weight) + C1 * weight + 32) / 64;
                p.Component(c) = static_cast<u16>(interpolated >> 8);
            }

            outBuf[j * blockWidth + i] = p.Pack();
        }
}

void Decompress(std::span<const uint8_t> data, uint32_t width, uint32_t height, uint32_t depth,
                uint32_t block_width, uint32_t block_height, std::span<uint8_t> output, bool srgb,
                bool parallel) {
    const u32 rows = Common::DivideUp(height, block_height);
    const u32 cols = Common::DivideUp(width, block_width);

    const auto decode_row = [=](u32 z, u32 y_index) {
        const u32 depth_offset = z * height * width * 4;
        const u32 y = y_index * block_height;
        for (u32 x_index = 0; x_index < cols; ++x_index) {
            const u32 block_index = (z * rows * cols) + (y_index * cols) + x_index;
            const u32 x = x_index * block_width;

            const std::span<const u8, 16> block_data{data.subspan(block_index * 16, 16)};

            std::array<u32, 12 * 12> texels;
            DecompressBlock(block_data, block_width, block_height, texels, srgb);

            const u32 decoded_width = (std::min)(block_width, width - x);
            const u32 decoded_height = (std::min)(block_height, height - y);

            const std::span<u8> out_row = output.subspan(depth_offset + (y * width + x) * 4);
            for (u32 h = 0; h < decoded_height; ++h) {
                std::memcpy(out_row.data() + h * width * 4, texels.data() + h * block_width,
                            decoded_width * 4);
            }
        }
    };

    constexpr u64 INLINE_TEXELS = 72 * 72;
    const u64 texels = static_cast<u64>(rows) * cols * block_width * block_height;
    if (!parallel || (depth == 1 && texels <= INLINE_TEXELS)) {
        for (u32 z = 0; z < depth; ++z) {
            for (u32 y = 0; y < rows; ++y) {
                decode_row(z, y);
            }
        }
        return;
    }

    Common::ThreadWorker& workers{GetThreadWorkers()};
    for (u32 z = 0; z < depth; ++z) {
        for (u32 y = 0; y < rows; ++y) {
            workers.QueueWork([decode_row, z, y] { decode_row(z, y); });
        }
        workers.WaitForRequests();
    }
}

struct BlockModeInfo {
    bool error;
    bool void_extent;
    bool void_extent_hdr;
    bool dual_plane;
    bool too_many_weights;
    u16 weight_bits;
    u8 grid_width;
    u8 grid_height;
};

static std::array<BlockModeInfo, 2048> MakeBlockModeInfos() {
    std::array<BlockModeInfo, 2048> infos{};
    for (u32 mode = 0; mode < infos.size(); ++mode) {
        const std::array<u8, 16> block{static_cast<u8>(mode), static_cast<u8>((mode >> 8) | 0x8)};
        InputBitStream strm(block);
        const TexelWeightParams params = DecodeBlockInfo(strm);
        BlockModeInfo& info = infos[mode];
        info.void_extent = params.m_bVoidExtentLDR || params.m_bVoidExtentHDR;
        info.void_extent_hdr = params.m_bVoidExtentHDR;
        info.error = params.m_bError && !info.void_extent;
        info.dual_plane = params.m_bDualPlane;
        const bool weights = !info.error && !info.void_extent;
        info.too_many_weights = weights && params.GetNumWeightValues() > 64;
        info.weight_bits = weights ? static_cast<u16>(params.GetPackedBitSize()) : u16{0};
        info.grid_width = weights ? static_cast<u8>(params.m_Width) : u8{0};
        info.grid_height = weights ? static_cast<u8>(params.m_Height) : u8{0};
    }
    return infos;
}

static const std::array<BlockModeInfo, 2048>& BlockModeInfos() {
    static const std::array<BlockModeInfo, 2048> mode_infos = MakeBlockModeInfos();
    return mode_infos;
}

static u32 PartitionModes(std::span<const u8> block, u32 low, u32 partitions, u32 weight_bits,
                          u32& extra_bits, u32* endpoint_values = nullptr) {
    const auto values_of = [](u32 mode) { return ((mode >> 2) + 1) * 2; };
    extra_bits = 0;
    if (endpoint_values != nullptr) {
        *endpoint_values = 0;
    }
    if (partitions == 1) {
        const u32 mode = (low >> 13) & 0xF;
        if (endpoint_values != nullptr) {
            *endpoint_values = values_of(mode);
        }
        return 1U << mode;
    }
    const u32 base_cem = (low >> 23) & 0x3F;
    const u32 base_mode = base_cem & 3;
    if (base_mode == 0) {
        if (endpoint_values != nullptr) {
            *endpoint_values = partitions * values_of(base_cem >> 2);
        }
        return 1U << (base_cem >> 2);
    }
    extra_bits = partitions == 2 ? 2 : partitions == 3 ? 5 : 8;
    const u32 extra_offset = 128 - weight_bits - extra_bits;
    u32 extra = 0;
    for (u32 bit = 0; bit < extra_bits; ++bit) {
        const u32 position = extra_offset + bit;
        extra |= ((block[position / 8] >> (position % 8)) & 1U) << bit;
    }
    u32 cem = ((extra << 6) | base_cem) >> 2;
    const u32 classes = cem;
    cem >>= partitions;
    u32 modes = 0;
    for (u32 i = 0; i < partitions; ++i) {
        const u32 mode = ((base_mode - (((classes >> i) & 1) != 0 ? 0 : 1)) << 2) |
                         ((cem >> (2 * i)) & 3);
        modes |= 1U << mode;
        if (endpoint_values != nullptr) {
            *endpoint_values += values_of(mode);
        }
    }
    return modes;
}

namespace {

constexpr u8 CLASSIFY_FALLBACK = 0xFF;
constexpr u32 CLASSIFY_TABLE_SIZE = 1U << 17;
using ClassifyTable = std::array<u8, CLASSIFY_TABLE_SIZE>;

ClassifyTable BuildClassifyTable(u32 block_width, u32 block_height) {
    constexpr u32 ColourModes = 0xFFC0;
    constexpr u32 AlphaModes = (1U << 4) | (1U << 5) | (1U << 10) | (1U << 12) | (1U << 13);
    constexpr u32 HdrModes = (1U << 2) | (1U << 3) | (1U << 7) | (1U << 11) | (1U << 14) | (1U << 15);
    constexpr u32 Everything = static_cast<u32>(Channels::Rgba);
    ClassifyTable table;
    table.fill(CLASSIFY_FALLBACK);
    const std::array<BlockModeInfo, 2048>& mode_infos = BlockModeInfos();
    for (u32 low = 0; low < CLASSIFY_TABLE_SIZE; ++low) {
        if ((low & 0x1800U) != 0) {
            continue;
        }
        const BlockModeInfo& info = mode_infos[low & 0x7FF];
        if (info.error || info.void_extent || info.dual_plane) {
            continue;
        }
        if (info.too_many_weights || info.grid_width > block_width ||
            info.grid_height > block_height || info.weight_bits < 24 || info.weight_bits > 96) {
            table[low] = Everything;
            continue;
        }
        const u32 mode = (low >> 13) & 0xFU;
        const u32 modes = 1U << mode;
        const u32 endpoint_values = ((mode >> 2) + 1) * 2;
        const u32 colour_bits = 128 - 17 - info.weight_bits;
        if ((modes & HdrModes) != 0 || endpoint_values > 18 || 17 + info.weight_bits > 128 ||
            colour_bits < (13 * endpoint_values + 4) / 5) {
            table[low] = Everything;
            continue;
        }
        u8 mask = 0;
        if ((modes & ColourModes) != 0) {
            mask |= static_cast<u8>(Channels::Rgb);
        }
        if ((modes & AlphaModes) != 0) {
            mask |= static_cast<u8>(Channels::LuminanceAlpha);
        }
        table[low] = mask;
    }
    return table;
}

const ClassifyTable& ClassifyTableFor(u32 block_width, u32 block_height) {
    struct Entry {
        u32 key;
        std::unique_ptr<ClassifyTable> table;
    };
    static std::mutex mutex;
    static std::vector<Entry> entries;
    const u32 key = (block_width << 8) | block_height;
    std::lock_guard lock{mutex};
    for (const Entry& entry : entries) {
        if (entry.key == key) {
            return *entry.table;
        }
    }
    auto table = std::make_unique<ClassifyTable>(BuildClassifyTable(block_width, block_height));
    const ClassifyTable& result = *table;
    entries.push_back({key, std::move(table)});
    return result;
}

}

bool IsOpaque(std::span<const uint8_t> data) {
    constexpr u32 AlphaModes = (1U << 4) | (1U << 5) | (1U << 10) | (1U << 12) | (1U << 13) |
                               (1U << 14) | (1U << 15);
    const std::array<BlockModeInfo, 2048>& mode_infos = BlockModeInfos();
    for (size_t offset = 0; offset + 16 <= data.size(); offset += 16) {
        const std::span<const u8> block = data.subspan(offset, 16);
        u32 low;
        std::memcpy(&low, block.data(), sizeof(low));
        const BlockModeInfo& info = mode_infos[low & 0x7FF];
        if (info.error) {
            continue;
        }
        if (info.void_extent) {
            if ((low & 0xC00) != 0xC00) {
                continue;
            }
            const u32 alpha = block[14] | (u32{block[15]} << 8);
            if (alpha != (info.void_extent_hdr ? 0x3C00U : 0xFFFFU)) {
                return false;
            }
            continue;
        }
        const u32 partitions = ((low >> 11) & 3) + 1;
        if (partitions == 4 && info.dual_plane) {
            continue;
        }
        const u32 weight_bits = info.weight_bits;
        if (partitions > 1 && ((low >> 23) & 3) != 0 && (weight_bits < 24 || weight_bits > 96)) {
            continue;
        }
        u32 extra_bits;
        if ((PartitionModes(block, low, partitions, weight_bits, extra_bits) & AlphaModes) != 0) {
            return false;
        }
    }
    return true;
}

Channels ClassifyChannels(std::span<const uint8_t> data, uint32_t block_width,
                          uint32_t block_height, bool* empty) {
    constexpr u32 ColourModes = 0xFFC0;
    constexpr u32 AlphaModes = (1U << 4) | (1U << 5) | (1U << 10) | (1U << 12) | (1U << 13);
    constexpr u32 HdrModes =
        (1U << 2) | (1U << 3) | (1U << 7) | (1U << 11) | (1U << 14) | (1U << 15);
    constexpr u32 Colour = static_cast<u32>(Channels::Rgb);
    constexpr u32 Alpha = static_cast<u32>(Channels::LuminanceAlpha);
    constexpr u32 Everything = static_cast<u32>(Channels::Rgba);
    const std::array<BlockModeInfo, 2048>& mode_infos = BlockModeInfos();
    const ClassifyTable& table = ClassifyTableFor(block_width, block_height);
    if (empty != nullptr) {
        *empty = false;
    }
    u32 found = 0;
    bool any_block = false;
    for (size_t offset = 0; offset + 16 <= data.size(); offset += 16) {
        const std::span<const u8> block = data.subspan(offset, 16);
        u32 low;
        std::memcpy(&low, block.data(), sizeof(low));
        const u8 fast = table[low & (CLASSIFY_TABLE_SIZE - 1)];
        if (fast != CLASSIFY_FALLBACK) {
            any_block = true;
            found |= fast;
            if (found == Everything) {
                return Channels::Rgba;
            }
            continue;
        }
        const BlockModeInfo& info = mode_infos[low & 0x7FF];
        if (info.error) {
            u64 high;
            u32 middle;
            std::memcpy(&middle, block.data() + 4, sizeof(middle));
            std::memcpy(&high, block.data() + 8, sizeof(high));
            if ((low | middle | high) == 0) {
                continue;
            }
            return Channels::Rgba;
        }
        any_block = true;
        if (info.void_extent) {
            if ((low & 0xC00) != 0xC00 || info.void_extent_hdr) {
                return Channels::Rgba;
            }
            u64_le header;
            std::memcpy(&header, block.data(), sizeof(header));
            const u64 coordinates = static_cast<u64>(header) >> 12;
            constexpr u64 mask = 0x1fff;
            if (!ValidVoidExtent(coordinates & mask, (coordinates >> 13) & mask,
                                 (coordinates >> 26) & mask, (coordinates >> 39) & mask)) {
                return Channels::Rgba;
            }
            std::array<u16, 4> rgba;
            std::memcpy(rgba.data(), block.data() + 8, sizeof(rgba));
            if (rgba[0] != rgba[1] || rgba[1] != rgba[2]) {
                found |= Colour;
            }
            if (rgba[3] != 0xFFFF) {
                found |= Alpha;
            }
        } else {
            const u32 partitions = ((low >> 11) & 3) + 1;
            const u32 weight_bits = info.weight_bits;
            if (info.too_many_weights || info.grid_width > block_width ||
                info.grid_height > block_height || (partitions == 4 && info.dual_plane) ||
                weight_bits < 24 || weight_bits > 96) {
                return Channels::Rgba;
            }
            u32 extra_bits;
            u32 endpoint_values;
            const u32 modes =
                PartitionModes(block, low, partitions, weight_bits, extra_bits, &endpoint_values);
            const u32 header_bits = partitions == 1 ? 17 : 29;
            const u32 selector_bits = info.dual_plane ? 2 : 0;
            if ((modes & HdrModes) != 0 || endpoint_values > 18 ||
                header_bits + extra_bits + selector_bits + weight_bits > 128) {
                return Channels::Rgba;
            }
            const u32 colour_bits = 128 - header_bits - extra_bits - selector_bits - weight_bits;
            if (colour_bits < (13 * endpoint_values + 4) / 5) {
                return Channels::Rgba;
            }
            if ((modes & ColourModes) != 0) {
                found |= Colour;
            }
            if ((modes & AlphaModes) != 0) {
                found |= Alpha;
            }
            if (info.dual_plane && (found & Colour) == 0) {
                const u32 position = 128 - weight_bits - extra_bits - selector_bits;
                u32 selector = 0;
                for (u32 bit = 0; bit < 2; ++bit) {
                    selector |= ((block[(position + bit) / 8] >> ((position + bit) % 8)) & 1U)
                                << bit;
                }
                if (selector != 3) {
                    found |= Colour;
                }
            }
        }
        if (found == Everything) {
            return Channels::Rgba;
        }
    }
    if (empty != nullptr) {
        *empty = !any_block;
    }
    return static_cast<Channels>(found);
}

}
