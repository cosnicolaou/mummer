#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <limits>
#include <mummer/sw_align.hh>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define MUMMER_USE_NEON 1
#define MUMMER_USE_X86_SIMD 0
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define MUMMER_USE_NEON 0
#define MUMMER_USE_X86_SIMD 1
#else
#define MUMMER_USE_NEON 0
#define MUMMER_USE_X86_SIMD 0
#endif

namespace mummer {
namespace sw_align {

//-- Characters used in creating the alignment edit matrix, DO NOT ALTER!
static const int DELETE = 0;
static const int INSERT = 1;
static const int MATCH  = 2;
static const int START  = 3;

static inline uint8_t packBT(int d, int i, int m, int mx) {
  return static_cast<uint8_t>((d & 3) | ((i & 3) << 2) | ((m & 3) << 4) | ((mx & 3) << 6));
}

static inline int32_t scoreMatchNuc(unsigned char ac, unsigned char bc) {
  const unsigned char ua = ac & 0xDFu;
  const unsigned char ub = bc & 0xDFu;
  if(ua == ub && (ua == 'A' || ua == 'C' || ua == 'G' || ua == 'T'))
    return 3;
  return -7;
}

static inline int32_t scoreMatchGeneric(int matrix_type, char ac, char bc) {
  if(!isalpha(static_cast<unsigned char>(ac)))
    ac = STOP_CHAR;
  if(!isalpha(static_cast<unsigned char>(bc)))
    bc = STOP_CHAR;
  return MATCH_SCORE[matrix_type][toupper(static_cast<unsigned char>(ac)) - 'A']
                                 [toupper(static_cast<unsigned char>(bc)) - 'A'];
}

static inline int scoreEdit32(int32_t del, int32_t ins, int32_t mat, int32_t& best) {
  if(del > ins) {
    if(del > mat) { best = del; return DELETE; }
    best = mat; return MATCH;
  } else if(ins > mat) {
    best = ins; return INSERT;
  } else {
    best = mat; return MATCH;
  }
}

static inline int scoreEdit16(int16_t del, int16_t ins, int16_t mat, int16_t& best) {
  if(del > ins) {
    if(del > mat) { best = del; return DELETE; }
    best = mat; return MATCH;
  } else if(ins > mat) {
    best = ins; return INSERT;
  } else {
    best = mat; return MATCH;
  }
}

static void generateDelta
     (DiagonalMatrix& Diag, long int FinishCt, long int FinishCDi,
      long int N, std::vector<long int>& Delta)
{
  auto& rpath = Diag.reverse_path;
  rpath.clear();

  long int Dct = FinishCt;
  long int CDi = FinishCDi;

  long int Di = CDi - Diag.diag_lbound[Dct];
  int edit = (Diag.bt_pool[Diag.diag_offset[Dct] + Di] >> 6) & 3;

  while(Dct >= 0) {
    Di = CDi - Diag.diag_lbound[Dct];
    const uint8_t b = Diag.bt_pool[Diag.diag_offset[Dct] + Di];
    const int used  = (b >> (2 * edit)) & 3;

    rpath.push_back(static_cast<char>(edit));
    switch(edit) {
    case DELETE:
      CDi = Dct-- <= N ? CDi - 1 : CDi;
      break;
    case INSERT:
      CDi = Dct-- <= N ? CDi : CDi + 1;
      break;
    case MATCH:
      CDi = Dct <= N ? CDi - 1 : (Dct == N + 1 ? CDi : CDi + 1);
      Dct -= 2;
      break;
    case START:
      Dct = -1;
      break;
    default:
      fprintf(stderr, "\nERROR: Invalid edit matrix entry,\n"
              "       please file a bug report\n");
      exit(EXIT_FAILURE);
    }
    edit = used;
  }

  long int Count = 1;
  for(long int Pi = static_cast<long int>(rpath.size()) - 2; Pi >= 0; --Pi) {
    switch(rpath[Pi]) {
    case DELETE:
      Delta.push_back(-Count);
      Count = 1;
      break;
    case INSERT:
      Delta.push_back(Count);
      Count = 1;
      break;
    case MATCH:
      Count++;
      break;
    case START:
      break;
    default:
      fprintf(stderr, "\nERROR: Invalid path matrix entry,\n"
              "       please file a bug report\n");
      exit(EXIT_FAILURE);
    }
  }
}

#if MUMMER_USE_NEON
// Fast 8-lane int16x8_t NEON anti-diagonal engine for NUCLEOTIDE non-forced alignments
// where scores are guaranteed within [-13000, +27000] (no 16-bit overflow possible).
template<bool DoTraceback, bool Forward>
static bool alignEngineNuc16NEON
     (const char* A, const char* B, long int N, long int M,
      int break_len, int banding, unsigned int m_o,
      DiagonalMatrix& Diag,
      long int& FinishCt, long int& FinishCDi, bool& TargetReached)
{
  static constexpr int16_t MIN_S16  = -25000;
  static constexpr int16_t OPEN_GAP = -10;
  static constexpr int16_t CONT_GAP = -7;
  static constexpr int16_t GOOD_S   = 3;
  static constexpr int16_t BAD_S    = -7;
  static constexpr long int Dir     = Forward ? 1 : -1;

  int32_t high_score  = MIN_S16;
  int32_t xhigh_score = MIN_S16;
  const int32_t max_diff = 3 * break_len;

  long int Dl         = 2;
  long int lbound     = 0;
  long int rbound     = 0;
  FinishCt            = 0;
  FinishCDi           = 0;
  long int xFinishCt  = 0;
  long int xFinishCDi = 0;

  double Dmid  = 0.5;
  double Dband = banding / 2.0;
  const long int L = N < M ? N : M;

  Diag.clear();
  {
    auto& D0 = Diag.s16[0];
    D0.ensure(1);
    D0.lbound  = lbound;
    D0.rbound  = rbound++;
    D0.del[0]  = MIN_S16;
    D0.ins[0]  = MIN_S16;
    D0.mat[0]  = 0;
    D0.maxv[0] = 0;
    if(DoTraceback) {
      Diag.diag_lbound.push_back(0);
      Diag.diag_offset.push_back(0);
      Diag.bt_pool.push_back(packBT(0, 0, START, MATCH));
    }
  }

  const int16x8_t v_open = vdupq_n_s16(OPEN_GAP);
  const int16x8_t v_cont = vdupq_n_s16(CONT_GAP);
  const int16x8_t v_good = vdupq_n_s16(GOOD_S);
  const int16x8_t v_bad  = vdupq_n_s16(BAD_S);
  const uint8x8_t v_mask_upper = vdup_n_u8(0xDF);
  const uint8x8_t v_A = vdup_n_u8('A');
  const uint8x8_t v_C = vdup_n_u8('C');
  const uint8x8_t v_G = vdup_n_u8('G');
  const uint8x8_t v_T = vdup_n_u8('T');
  const uint16x8_t v_DEL = vdupq_n_u16(DELETE);
  const uint16x8_t v_INS = vdupq_n_u16(INSERT);
  const uint16x8_t v_MAT = vdupq_n_u16(MATCH);

  long int Dct;
  for(Dct = 1; Dct <= N + M && (Dct - FinishCt) <= break_len && lbound <= rbound; ++Dct) {
    const long int Ds = rbound - lbound + 1;
    auto& CurD = Diag.s16[Dct % 3];
    CurD.ensure(static_cast<size_t>(Ds));
    CurD.lbound = lbound;
    CurD.rbound = rbound;

    uint8_t* cur_bt = nullptr;
    if(DoTraceback) {
      Diag.diag_lbound.push_back(lbound);
      const size_t off = Diag.bt_pool.size();
      Diag.diag_offset.push_back(off);
      Diag.bt_pool.resize(off + static_cast<size_t>(Ds));
      cur_bt = Diag.bt_pool.data() + off;
    }

    int Iadj, Madj;
    if(Dct <= N) {
      Iadj = 0;
      Madj = -1;
    } else {
      Iadj = 1;
      Madj = (Dct == N + 1) ? 0 : 1;
    }
    const int Dadj = Iadj - 1;

    const auto& PrevD  = Diag.s16[(Dct - 1) % 3];
    const long int PDs = PrevD.rbound - PrevD.lbound + 1;
    const long int pdi0 = lbound + Dadj - PrevD.lbound;

    const auto& PPrevD  = Diag.s16[(Dct >= 2 ? (Dct - 2) : 0) % 3];
    const long int PPDs = (Dct >= 2) ? (PPrevD.rbound - PPrevD.lbound + 1) : 0;
    const long int ppdi0 = (Dct >= 2) ? (lbound + Madj - PPrevD.lbound) : 0;

    const int16_t* p_del_arr  = PrevD.del.data();
    const int16_t* p_ins_arr  = PrevD.ins.data();
    const int16_t* p_mat_arr  = PrevD.mat.data();
    const int16_t* pp_del_arr = PPrevD.del.data();
    const int16_t* pp_ins_arr = PPrevD.ins.data();
    const int16_t* pp_mat_arr = PPrevD.mat.data();

    int16_t* c_del_arr = CurD.del.data();
    int16_t* c_ins_arr = CurD.ins.data();
    int16_t* c_mat_arr = CurD.mat.data();
    int16_t* c_max_arr = CurD.maxv.data();

    const long int a0 = (Dct <= N ? (Dct - lbound) : (N - lbound)) * Dir;
    const long int b0 = (Dct <= N ? lbound : (Dct - N + lbound)) * Dir;

    // Scalar helper for boundary cells
    auto do_scalar = [&](long int Di) {
      const long int pdi  = pdi0 + Di;
      const long int ppdi = ppdi0 + Di;

      int16_t dv = MIN_S16;
      int du = 0;
      if(pdi >= 0 && pdi < PDs) {
        int16_t d0 = static_cast<int16_t>(std::max<int32_t>(-32768, int32_t(p_del_arr[pdi]) + CONT_GAP));
        int16_t i0 = static_cast<int16_t>(std::max<int32_t>(-32768, int32_t(p_ins_arr[pdi]) + OPEN_GAP));
        int16_t m0 = static_cast<int16_t>(std::max<int32_t>(-32768, int32_t(p_mat_arr[pdi]) + OPEN_GAP));
        du = scoreEdit16(d0, i0, m0, dv);
      }

      int16_t iv = MIN_S16;
      int iu = 0;
      const long int pdi_ins = pdi + 1;
      if(pdi_ins >= 0 && pdi_ins < PDs) {
        int16_t d0 = static_cast<int16_t>(std::max<int32_t>(-32768, int32_t(p_del_arr[pdi_ins]) + OPEN_GAP));
        int16_t i0 = static_cast<int16_t>(std::max<int32_t>(-32768, int32_t(p_ins_arr[pdi_ins]) + CONT_GAP));
        int16_t m0 = static_cast<int16_t>(std::max<int32_t>(-32768, int32_t(p_mat_arr[pdi_ins]) + OPEN_GAP));
        iu = scoreEdit16(d0, i0, m0, iv);
      }

      int16_t mv = MIN_S16;
      int mu = 0;
      if(Dct >= 2 && ppdi >= 0 && ppdi < PPDs) {
        mu = scoreEdit16(pp_del_arr[ppdi], pp_ins_arr[ppdi], pp_mat_arr[ppdi], mv);
        const int32_t sc = scoreMatchNuc(static_cast<unsigned char>(A[a0 - Di * Dir]),
                                         static_cast<unsigned char>(B[b0 + Di * Dir]));
        mv = static_cast<int16_t>(std::clamp<int32_t>(int32_t(mv) + sc, -32768, 32767));
      }

      int16_t mxv;
      const int mxe = scoreEdit16(dv, iv, mv, mxv);
      c_del_arr[Di] = dv;
      c_ins_arr[Di] = iv;
      c_mat_arr[Di] = mv;
      c_max_arr[Di] = mxv;
      if(DoTraceback)
        cur_bt[Di] = packBT(du, iu, mu, mxe);
      return mxv;
    };

    int16_t diag_max = MIN_S16;
    long int v_start = Ds;
    long int v_end   = Ds;
    if(Dct >= 2 && Ds >= 8) {
      v_start = std::max<long int>(0, std::max<long int>(-pdi0, -ppdi0));
      v_end   = std::min<long int>(Ds, std::min<long int>(PDs - 1 - pdi0, PPDs - ppdi0));
      if(v_start > v_end) v_start = v_end = Ds;
    }

    long int Di = 0;
    for(; Di < v_start; ++Di) {
      int16_t v = do_scalar(Di);
      if(v > diag_max) diag_max = v;
    }

    int16x8_t v_dmax = vdupq_n_s16(diag_max);
    for(; Di + 8 <= v_end; Di += 8) {
      const long int pdi  = pdi0 + Di;
      const long int ppdi = ppdi0 + Di;

      // DELETE from PrevD[pdi]
      int16x8_t pd_del = vqaddq_s16(vld1q_s16(p_del_arr + pdi), v_cont);
      int16x8_t pd_ins = vqaddq_s16(vld1q_s16(p_ins_arr + pdi), v_open);
      int16x8_t pd_mat = vqaddq_s16(vld1q_s16(p_mat_arr + pdi), v_open);
      int16x8_t d_m1   = vmaxq_s16(pd_del, pd_ins);
      int16x8_t v_dv   = vmaxq_s16(d_m1, pd_mat);

      // INSERT from PrevD[pdi + 1]
      int16x8_t pi_del = vqaddq_s16(vld1q_s16(p_del_arr + pdi + 1), v_open);
      int16x8_t pi_ins = vqaddq_s16(vld1q_s16(p_ins_arr + pdi + 1), v_cont);
      int16x8_t pi_mat = vqaddq_s16(vld1q_s16(p_mat_arr + pdi + 1), v_open);
      int16x8_t i_m1   = vmaxq_s16(pi_del, pi_ins);
      int16x8_t v_iv   = vmaxq_s16(i_m1, pi_mat);

      // MATCH from PPrevD[ppdi]
      int16x8_t pm_del = vld1q_s16(pp_del_arr + ppdi);
      int16x8_t pm_ins = vld1q_s16(pp_ins_arr + ppdi);
      int16x8_t pm_mat = vld1q_s16(pp_mat_arr + ppdi);
      int16x8_t m_m1   = vmaxq_s16(pm_del, pm_ins);
      int16x8_t v_mv   = vmaxq_s16(m_m1, pm_mat);

      // Score 8 base pairs in NEON
      uint8x8_t va, vb;
      if(Forward) {
        va = vrev64_u8(vld1_u8(reinterpret_cast<const uint8_t*>(A + a0 - Di - 7)));
        vb = vld1_u8(reinterpret_cast<const uint8_t*>(B + b0 + Di));
      } else {
        va = vld1_u8(reinterpret_cast<const uint8_t*>(A + a0 + Di));
        vb = vrev64_u8(vld1_u8(reinterpret_cast<const uint8_t*>(B + b0 - Di - 7)));
      }
      uint8x8_t ua      = vand_u8(va, v_mask_upper);
      uint8x8_t ub      = vand_u8(vb, v_mask_upper);
      uint8x8_t eq      = vceq_u8(ua, ub);
      uint8x8_t is_acgt = vorr_u8(vorr_u8(vceq_u8(ua, v_A), vceq_u8(ua, v_C)),
                                  vorr_u8(vceq_u8(ua, v_G), vceq_u8(ua, v_T)));
      uint8x8_t mm8     = vand_u8(eq, is_acgt);
      uint16x8_t mm16   = vreinterpretq_u16_s16(vmovl_s8(vreinterpret_s8_u8(mm8)));
      int16x8_t v_sc    = vbslq_s16(mm16, v_good, v_bad);
      v_mv = vqaddq_s16(v_mv, v_sc);

      // Cell max
      int16x8_t c_m1  = vmaxq_s16(v_dv, v_iv);
      int16x8_t v_mxv = vmaxq_s16(c_m1, v_mv);
      v_dmax = vmaxq_s16(v_dmax, v_mxv);

      vst1q_s16(c_del_arr + Di, v_dv);
      vst1q_s16(c_ins_arr + Di, v_iv);
      vst1q_s16(c_mat_arr + Di, v_mv);
      vst1q_s16(c_max_arr + Di, v_mxv);

      if(DoTraceback) {
        uint16x8_t d_c1 = vbslq_u16(vcgtq_s16(pd_del, pd_ins), v_DEL, v_INS);
        uint16x8_t d_u  = vbslq_u16(vcgtq_s16(d_m1, pd_mat), d_c1, v_MAT);

        uint16x8_t i_c1 = vbslq_u16(vcgtq_s16(pi_del, pi_ins), v_DEL, v_INS);
        uint16x8_t i_u  = vbslq_u16(vcgtq_s16(i_m1, pi_mat), i_c1, v_MAT);

        uint16x8_t m_c1 = vbslq_u16(vcgtq_s16(pm_del, pm_ins), v_DEL, v_INS);
        uint16x8_t m_u  = vbslq_u16(vcgtq_s16(m_m1, pm_mat), m_c1, v_MAT);

        uint16x8_t x_c1 = vbslq_u16(vcgtq_s16(v_dv, v_iv), v_DEL, v_INS);
        uint16x8_t x_u  = vbslq_u16(vcgtq_s16(c_m1, v_mv), x_c1, v_MAT);

        uint16x8_t bt16 = vorrq_u16(vorrq_u16(d_u, vshlq_n_u16(i_u, 2)),
                                    vorrq_u16(vshlq_n_u16(m_u, 4), vshlq_n_u16(x_u, 6)));
        vst1_u8(cur_bt + Di, vmovn_u16(bt16));
      }
    }
    diag_max = vmaxvq_s16(v_dmax);

    for(; Di < Ds; ++Di) {
      int16_t v = do_scalar(Di);
      if(v > diag_max) diag_max = v;
    }

    if(static_cast<int32_t>(diag_max) >= high_score) {
      high_score = diag_max;
      FinishCt   = Dct;
      for(long int k = Ds - 1; k >= 0; --k) {
        if(c_max_arr[k] == diag_max) {
          FinishCDi = lbound + k;
          break;
        }
      }
    }

    // Non-optimal sequence end score
    if((m_o & SEQEND_BIT) && Dct >= L) {
      if(L == N) {
        if(lbound == 0 && c_max_arr[0] >= xhigh_score) {
          xhigh_score = c_max_arr[0];
          xFinishCt   = Dct;
          xFinishCDi  = 0;
        }
      } else {
        if(rbound == M && c_max_arr[M - lbound] >= xhigh_score) {
          xhigh_score = c_max_arr[M - lbound];
          xFinishCt   = Dct;
          xFinishCDi  = M;
        }
      }
    }

    // Trim hopeless diagonal nodes
    const int32_t trim_thresh = high_score - max_diff;
    for(long int k = 0; k < Ds; ++k) {
      if(static_cast<int32_t>(c_max_arr[k]) < trim_thresh)
        lbound++;
      else
        break;
    }
    for(long int k = Ds - 1; k >= 0; --k) {
      if(static_cast<int32_t>(c_max_arr[k]) < trim_thresh)
        rbound--;
      else
        break;
    }

    if(Dct < N && Dct < M) {
      Dl++; rbound++; Dmid = (Dct + 1) / 2.0;
    } else if(Dct >= N && Dct >= M) {
      Dl--; lbound--; Dmid = N - (Dct + 1) / 2.0;
    } else if(Dct >= N) {
      lbound--; Dmid = N - (Dct + 1) / 2.0;
    } else {
      rbound++; Dmid = (Dct + 1) / 2.0;
    }

    if(Dband > 0) {
      long int tlb = static_cast<long int>(ceil(Dmid - Dband));
      if(lbound < tlb) lbound = tlb;
      long int trb = static_cast<long int>(floor(Dmid + Dband));
      if(rbound > trb) rbound = trb;
    }

    if(lbound < 0) lbound = 0;
    if(rbound >= Dl) rbound = Dl - 1;
  }
  Dct--;

  TargetReached = false;
  if(Dct == N + M) {
    if((~m_o & OPTIMAL_BIT) || (m_o & SEQEND_BIT)) {
      TargetReached = true;
      FinishCt      = N + M;
      FinishCDi     = 0;
    } else if(FinishCt == Dct) {
      TargetReached = true;
    }
  } else if((m_o & SEQEND_BIT) && xFinishCt != 0) {
    FinishCt  = xFinishCt;
    FinishCDi = xFinishCDi;
  }
  return true;
}
#endif // MUMMER_USE_NEON

#if MUMMER_USE_X86_SIMD
static int detectX86Simd() {
  __builtin_cpu_init();
  if(__builtin_cpu_supports("avx512f") &&
     __builtin_cpu_supports("avx512bw") &&
     __builtin_cpu_supports("avx512vl")) return 3;
  if(__builtin_cpu_supports("avx2"))     return 2;
  if(__builtin_cpu_supports("sse4.1"))   return 1;
  return 0;
}

// 32-lane int16_t AVX-512 (with 16-lane AVX2 tail) anti-diagonal engine for NUCLEOTIDE non-forced alignments
template<bool DoTraceback, bool Forward>
__attribute__((target("avx512f,avx512bw,avx512vl")))
static void alignEngineNuc16AVX512
     (const char* A, const char* B, long int N, long int M,
      int break_len, int banding, unsigned int m_o,
      DiagonalMatrix& Diag,
      long int& FinishCt, long int& FinishCDi, bool& TargetReached)
{
  static constexpr int16_t MIN_S16  = -25000;
  static constexpr int16_t OPEN_GAP = -10;
  static constexpr int16_t CONT_GAP = -7;
  static constexpr int16_t GOOD_S   = 3;
  static constexpr int16_t BAD_S    = -7;
  static constexpr long int Dir     = Forward ? 1 : -1;

  int32_t high_score  = MIN_S16;
  int32_t xhigh_score = MIN_S16;
  const int32_t max_diff = 3 * break_len;

  long int Dl         = 2;
  long int lbound     = 0;
  long int rbound     = 0;
  FinishCt            = 0;
  FinishCDi           = 0;
  long int xFinishCt  = 0;
  long int xFinishCDi = 0;

  double Dmid  = 0.5;
  double Dband = banding / 2.0;
  const long int L = N < M ? N : M;

  Diag.clear();
  {
    auto& D0 = Diag.s16[0];
    D0.ensure(1);
    D0.lbound  = lbound;
    D0.rbound  = rbound++;
    D0.del[0]  = MIN_S16;
    D0.ins[0]  = MIN_S16;
    D0.mat[0]  = 0;
    D0.maxv[0] = 0;
    if(DoTraceback) {
      Diag.diag_lbound.push_back(0);
      Diag.diag_offset.push_back(0);
      Diag.bt_pool.push_back(packBT(0, 0, START, MATCH));
    }
  }

  const __m512i v_open = _mm512_set1_epi16(OPEN_GAP);
  const __m512i v_cont = _mm512_set1_epi16(CONT_GAP);
  const __m512i v_good = _mm512_set1_epi16(GOOD_S);
  const __m512i v_bad  = _mm512_set1_epi16(BAD_S);
  const __m512i v_DEL  = _mm512_set1_epi16(DELETE);
  const __m512i v_INS  = _mm512_set1_epi16(INSERT);
  const __m512i v_MAT  = _mm512_set1_epi16(MATCH);
  const __m256i v_rev16_256 = _mm256_setr_epi8(
      15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,
      15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
  const __m256i v_mask_upper = _mm256_set1_epi8(static_cast<char>(0xDF));
  const __m256i v_A = _mm256_set1_epi8('A');
  const __m256i v_C = _mm256_set1_epi8('C');
  const __m256i v_G = _mm256_set1_epi8('G');
  const __m256i v_T = _mm256_set1_epi8('T');

  const __m256i v256_open = _mm256_set1_epi16(OPEN_GAP);
  const __m256i v256_cont = _mm256_set1_epi16(CONT_GAP);
  const __m256i v256_good = _mm256_set1_epi16(GOOD_S);
  const __m256i v256_bad  = _mm256_set1_epi16(BAD_S);
  const __m256i v256_DEL  = _mm256_set1_epi16(DELETE);
  const __m256i v256_INS  = _mm256_set1_epi16(INSERT);
  const __m256i v256_MAT  = _mm256_set1_epi16(MATCH);
  const __m128i v128_rev16 = _mm_setr_epi8(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
  const __m128i v128_mask_upper = _mm_set1_epi8(static_cast<char>(0xDF));
  const __m128i v128_A = _mm_set1_epi8('A');
  const __m128i v128_C = _mm_set1_epi8('C');
  const __m128i v128_G = _mm_set1_epi8('G');
  const __m128i v128_T = _mm_set1_epi8('T');

  long int Dct;
  for(Dct = 1; Dct <= N + M && (Dct - FinishCt) <= break_len && lbound <= rbound; ++Dct) {
    const long int Ds = rbound - lbound + 1;
    auto& CurD = Diag.s16[Dct % 3];
    CurD.ensure(static_cast<size_t>(Ds));
    CurD.lbound = lbound;
    CurD.rbound = rbound;

    uint8_t* cur_bt = nullptr;
    if(DoTraceback) {
      Diag.diag_lbound.push_back(lbound);
      const size_t off = Diag.bt_pool.size();
      Diag.diag_offset.push_back(off);
      Diag.bt_pool.resize(off + static_cast<size_t>(Ds));
      cur_bt = Diag.bt_pool.data() + off;
    }

    int Iadj, Madj;
    if(Dct <= N) {
      Iadj = 0;
      Madj = -1;
    } else {
      Iadj = 1;
      Madj = (Dct == N + 1) ? 0 : 1;
    }
    const int Dadj = Iadj - 1;

    const auto& PrevD    = Diag.s16[(Dct - 1) % 3];
    const long int PDs   = PrevD.rbound - PrevD.lbound + 1;
    const long int pdi0  = lbound + Dadj - PrevD.lbound;

    const auto& PPrevD   = Diag.s16[(Dct >= 2 ? (Dct - 2) : 0) % 3];
    const long int PPDs  = (Dct >= 2) ? (PPrevD.rbound - PPrevD.lbound + 1) : 0;
    const long int ppdi0 = (Dct >= 2) ? (lbound + Madj - PPrevD.lbound) : 0;

    const int16_t* p_del_arr  = PrevD.del.data();
    const int16_t* p_ins_arr  = PrevD.ins.data();
    const int16_t* p_mat_arr  = PrevD.mat.data();
    const int16_t* pp_del_arr = PPrevD.del.data();
    const int16_t* pp_ins_arr = PPrevD.ins.data();
    const int16_t* pp_mat_arr = PPrevD.mat.data();

    int16_t* c_del_arr = CurD.del.data();
    int16_t* c_ins_arr = CurD.ins.data();
    int16_t* c_mat_arr = CurD.mat.data();
    int16_t* c_max_arr = CurD.maxv.data();

    const long int a0 = (Dct <= N ? (Dct - lbound) : (N - lbound)) * Dir;
    const long int b0 = (Dct <= N ? lbound : (Dct - N + lbound)) * Dir;

    auto do_scalar = [&](long int Di) {
      const long int pdi  = pdi0 + Di;
      const long int ppdi = ppdi0 + Di;

      int16_t dv = MIN_S16;
      int du = 0;
      if(pdi >= 0 && pdi < PDs) {
        int16_t d0 = static_cast<int16_t>(std::max<int32_t>(-32768, int32_t(p_del_arr[pdi]) + CONT_GAP));
        int16_t i0 = static_cast<int16_t>(std::max<int32_t>(-32768, int32_t(p_ins_arr[pdi]) + OPEN_GAP));
        int16_t m0 = static_cast<int16_t>(std::max<int32_t>(-32768, int32_t(p_mat_arr[pdi]) + OPEN_GAP));
        du = scoreEdit16(d0, i0, m0, dv);
      }

      int16_t iv = MIN_S16;
      int iu = 0;
      const long int pdi_ins = pdi + 1;
      if(pdi_ins >= 0 && pdi_ins < PDs) {
        int16_t d0 = static_cast<int16_t>(std::max<int32_t>(-32768, int32_t(p_del_arr[pdi_ins]) + OPEN_GAP));
        int16_t i0 = static_cast<int16_t>(std::max<int32_t>(-32768, int32_t(p_ins_arr[pdi_ins]) + CONT_GAP));
        int16_t m0 = static_cast<int16_t>(std::max<int32_t>(-32768, int32_t(p_mat_arr[pdi_ins]) + OPEN_GAP));
        iu = scoreEdit16(d0, i0, m0, iv);
      }

      int16_t mv = MIN_S16;
      int mu = 0;
      if(Dct >= 2 && ppdi >= 0 && ppdi < PPDs) {
        mu = scoreEdit16(pp_del_arr[ppdi], pp_ins_arr[ppdi], pp_mat_arr[ppdi], mv);
        const int32_t sc = scoreMatchNuc(static_cast<unsigned char>(A[a0 - Di * Dir]),
                                         static_cast<unsigned char>(B[b0 + Di * Dir]));
        mv = static_cast<int16_t>(std::clamp<int32_t>(int32_t(mv) + sc, -32768, 32767));
      }

      int16_t mxv;
      const int mxe = scoreEdit16(dv, iv, mv, mxv);
      c_del_arr[Di] = dv;
      c_ins_arr[Di] = iv;
      c_mat_arr[Di] = mv;
      c_max_arr[Di] = mxv;
      if(DoTraceback)
        cur_bt[Di] = packBT(du, iu, mu, mxe);
      return mxv;
    };

    int16_t diag_max = MIN_S16;
    long int v_start = Ds;
    long int v_end   = Ds;
    if(Dct >= 2 && Ds >= 16) {
      v_start = std::max<long int>(0, std::max<long int>(-pdi0, -ppdi0));
      v_end   = std::min<long int>(Ds, std::min<long int>(PDs - 1 - pdi0, PPDs - ppdi0));
      if(v_start > v_end) v_start = v_end = Ds;
    }

    long int Di = 0;
    for(; Di < v_start; ++Di) {
      int16_t v = do_scalar(Di);
      if(v > diag_max) diag_max = v;
    }

    // 32-lane AVX-512 main loop
    __m512i v_dmax = _mm512_set1_epi16(diag_max);
    for(; Di + 32 <= v_end; Di += 32) {
      const long int pdi  = pdi0 + Di;
      const long int ppdi = ppdi0 + Di;

      __m512i pd_del = _mm512_adds_epi16(_mm512_loadu_si512(p_del_arr + pdi), v_cont);
      __m512i pd_ins = _mm512_adds_epi16(_mm512_loadu_si512(p_ins_arr + pdi), v_open);
      __m512i pd_mat = _mm512_adds_epi16(_mm512_loadu_si512(p_mat_arr + pdi), v_open);
      __m512i d_m1   = _mm512_max_epi16(pd_del, pd_ins);
      __m512i v_dv   = _mm512_max_epi16(d_m1, pd_mat);

      __m512i pi_del = _mm512_adds_epi16(_mm512_loadu_si512(p_del_arr + pdi + 1), v_open);
      __m512i pi_ins = _mm512_adds_epi16(_mm512_loadu_si512(p_ins_arr + pdi + 1), v_cont);
      __m512i pi_mat = _mm512_adds_epi16(_mm512_loadu_si512(p_mat_arr + pdi + 1), v_open);
      __m512i i_m1   = _mm512_max_epi16(pi_del, pi_ins);
      __m512i v_iv   = _mm512_max_epi16(i_m1, pi_mat);

      __m512i pm_del = _mm512_loadu_si512(pp_del_arr + ppdi);
      __m512i pm_ins = _mm512_loadu_si512(pp_ins_arr + ppdi);
      __m512i pm_mat = _mm512_loadu_si512(pp_mat_arr + ppdi);
      __m512i m_m1   = _mm512_max_epi16(pm_del, pm_ins);
      __m512i v_mv   = _mm512_max_epi16(m_m1, pm_mat);

      __m256i va, vb;
      if(Forward) {
        __m256i ra = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(A + a0 - Di - 31)), v_rev16_256);
        va = _mm256_permute2x128_si256(ra, ra, 0x01);
        vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(B + b0 + Di));
      } else {
        va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(A + a0 + Di));
        __m256i rb = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(B + b0 - Di - 31)), v_rev16_256);
        vb = _mm256_permute2x128_si256(rb, rb, 0x01);
      }
      __m256i ua = _mm256_and_si256(va, v_mask_upper);
      __m256i ub = _mm256_and_si256(vb, v_mask_upper);
      __mmask32 eq      = _mm256_cmpeq_epi8_mask(ua, ub);
      __mmask32 is_acgt = _mm256_cmpeq_epi8_mask(ua, v_A) | _mm256_cmpeq_epi8_mask(ua, v_C) |
                          _mm256_cmpeq_epi8_mask(ua, v_G) | _mm256_cmpeq_epi8_mask(ua, v_T);
      __m512i v_sc      = _mm512_mask_blend_epi16(eq & is_acgt, v_bad, v_good);
      v_mv = _mm512_adds_epi16(v_mv, v_sc);

      __m512i c_m1  = _mm512_max_epi16(v_dv, v_iv);
      __m512i v_mxv = _mm512_max_epi16(c_m1, v_mv);
      v_dmax = _mm512_max_epi16(v_dmax, v_mxv);

      _mm512_storeu_si512(c_del_arr + Di, v_dv);
      _mm512_storeu_si512(c_ins_arr + Di, v_iv);
      _mm512_storeu_si512(c_mat_arr + Di, v_mv);
      _mm512_storeu_si512(c_max_arr + Di, v_mxv);

      if(DoTraceback) {
        __m512i d_c1 = _mm512_mask_blend_epi16(_mm512_cmpgt_epi16_mask(pd_del, pd_ins), v_INS, v_DEL);
        __m512i d_u  = _mm512_mask_blend_epi16(_mm512_cmpgt_epi16_mask(d_m1, pd_mat), v_MAT, d_c1);

        __m512i i_c1 = _mm512_mask_blend_epi16(_mm512_cmpgt_epi16_mask(pi_del, pi_ins), v_INS, v_DEL);
        __m512i i_u  = _mm512_mask_blend_epi16(_mm512_cmpgt_epi16_mask(i_m1, pi_mat), v_MAT, i_c1);

        __m512i m_c1 = _mm512_mask_blend_epi16(_mm512_cmpgt_epi16_mask(pm_del, pm_ins), v_INS, v_DEL);
        __m512i m_u  = _mm512_mask_blend_epi16(_mm512_cmpgt_epi16_mask(m_m1, pm_mat), v_MAT, m_c1);

        __m512i x_c1 = _mm512_mask_blend_epi16(_mm512_cmpgt_epi16_mask(v_dv, v_iv), v_INS, v_DEL);
        __m512i x_u  = _mm512_mask_blend_epi16(_mm512_cmpgt_epi16_mask(c_m1, v_mv), v_MAT, x_c1);

        __m512i bt16 = _mm512_or_si512(_mm512_or_si512(d_u, _mm512_slli_epi16(i_u, 2)),
                                       _mm512_or_si512(_mm512_slli_epi16(m_u, 4), _mm512_slli_epi16(x_u, 6)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cur_bt + Di), _mm512_cvtepi16_epi8(bt16));
      }
    }

    __m256i m256 = _mm256_max_epi16(_mm512_castsi512_si256(v_dmax), _mm512_extracti64x4_epi64(v_dmax, 1));

    // Optional 16-lane AVX2 cleanup step for diagonals with 16..31 remaining elements
    if(Di + 16 <= v_end) {
      const long int pdi  = pdi0 + Di;
      const long int ppdi = ppdi0 + Di;

      __m256i pd_del = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_del_arr + pdi)), v256_cont);
      __m256i pd_ins = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_ins_arr + pdi)), v256_open);
      __m256i pd_mat = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_mat_arr + pdi)), v256_open);
      __m256i d_m1   = _mm256_max_epi16(pd_del, pd_ins);
      __m256i v_dv   = _mm256_max_epi16(d_m1, pd_mat);

      __m256i pi_del = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_del_arr + pdi + 1)), v256_open);
      __m256i pi_ins = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_ins_arr + pdi + 1)), v256_cont);
      __m256i pi_mat = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_mat_arr + pdi + 1)), v256_open);
      __m256i i_m1   = _mm256_max_epi16(pi_del, pi_ins);
      __m256i v_iv   = _mm256_max_epi16(i_m1, pi_mat);

      __m256i pm_del = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pp_del_arr + ppdi));
      __m256i pm_ins = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pp_ins_arr + ppdi));
      __m256i pm_mat = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pp_mat_arr + ppdi));
      __m256i m_m1   = _mm256_max_epi16(pm_del, pm_ins);
      __m256i v_mv   = _mm256_max_epi16(m_m1, pm_mat);

      __m128i va, vb;
      if(Forward) {
        va = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(A + a0 - Di - 15)), v128_rev16);
        vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(B + b0 + Di));
      } else {
        va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(A + a0 + Di));
        vb = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(B + b0 - Di - 15)), v128_rev16);
      }
      __m128i ua      = _mm_and_si128(va, v128_mask_upper);
      __m128i ub      = _mm_and_si128(vb, v128_mask_upper);
      __mmask16 eq    = _mm_cmpeq_epi8_mask(ua, ub);
      __mmask16 acgt  = _mm_cmpeq_epi8_mask(ua, v128_A) | _mm_cmpeq_epi8_mask(ua, v128_C) |
                        _mm_cmpeq_epi8_mask(ua, v128_G) | _mm_cmpeq_epi8_mask(ua, v128_T);
      __m256i v_sc    = _mm256_mask_blend_epi16(eq & acgt, v256_bad, v256_good);
      v_mv = _mm256_adds_epi16(v_mv, v_sc);

      __m256i c_m1  = _mm256_max_epi16(v_dv, v_iv);
      __m256i v_mxv = _mm256_max_epi16(c_m1, v_mv);
      m256 = _mm256_max_epi16(m256, v_mxv);

      _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_del_arr + Di), v_dv);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_ins_arr + Di), v_iv);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_mat_arr + Di), v_mv);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_max_arr + Di), v_mxv);

      if(DoTraceback) {
        __m256i d_c1 = _mm256_mask_blend_epi16(_mm256_cmpgt_epi16_mask(pd_del, pd_ins), v256_INS, v256_DEL);
        __m256i d_u  = _mm256_mask_blend_epi16(_mm256_cmpgt_epi16_mask(d_m1, pd_mat), v256_MAT, d_c1);

        __m256i i_c1 = _mm256_mask_blend_epi16(_mm256_cmpgt_epi16_mask(pi_del, pi_ins), v256_INS, v256_DEL);
        __m256i i_u  = _mm256_mask_blend_epi16(_mm256_cmpgt_epi16_mask(i_m1, pi_mat), v256_MAT, i_c1);

        __m256i m_c1 = _mm256_mask_blend_epi16(_mm256_cmpgt_epi16_mask(pm_del, pm_ins), v256_INS, v256_DEL);
        __m256i m_u  = _mm256_mask_blend_epi16(_mm256_cmpgt_epi16_mask(m_m1, pm_mat), v256_MAT, m_c1);

        __m256i x_c1 = _mm256_mask_blend_epi16(_mm256_cmpgt_epi16_mask(v_dv, v_iv), v256_INS, v256_DEL);
        __m256i x_u  = _mm256_mask_blend_epi16(_mm256_cmpgt_epi16_mask(c_m1, v_mv), v256_MAT, x_c1);

        __m256i bt16 = _mm256_or_si256(_mm256_or_si256(d_u, _mm256_slli_epi16(i_u, 2)),
                                       _mm256_or_si256(_mm256_slli_epi16(m_u, 4), _mm256_slli_epi16(x_u, 6)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(cur_bt + Di), _mm256_cvtepi16_epi8(bt16));
      }
      Di += 16;
    }

    {
      __m128i m128 = _mm_max_epi16(_mm256_castsi256_si128(m256), _mm256_extracti128_si256(m256, 1));
      m128 = _mm_max_epi16(m128, _mm_srli_si128(m128, 8));
      m128 = _mm_max_epi16(m128, _mm_srli_si128(m128, 4));
      m128 = _mm_max_epi16(m128, _mm_srli_si128(m128, 2));
      diag_max = static_cast<int16_t>(_mm_extract_epi16(m128, 0));
    }

    for(; Di < Ds; ++Di) {
      int16_t v = do_scalar(Di);
      if(v > diag_max) diag_max = v;
    }

    if(static_cast<int32_t>(diag_max) >= high_score) {
      high_score = diag_max;
      FinishCt   = Dct;
      for(long int k = Ds - 1; k >= 0; --k) {
        if(c_max_arr[k] == diag_max) {
          FinishCDi = lbound + k;
          break;
        }
      }
    }

    if((m_o & SEQEND_BIT) && Dct >= L) {
      if(L == N) {
        if(lbound == 0 && c_max_arr[0] >= xhigh_score) {
          xhigh_score = c_max_arr[0];
          xFinishCt   = Dct;
          xFinishCDi  = 0;
        }
      } else {
        if(rbound == M && c_max_arr[M - lbound] >= xhigh_score) {
          xhigh_score = c_max_arr[M - lbound];
          xFinishCt   = Dct;
          xFinishCDi  = M;
        }
      }
    }

    const int32_t trim_thresh = high_score - max_diff;
    for(long int k = 0; k < Ds; ++k) {
      if(static_cast<int32_t>(c_max_arr[k]) < trim_thresh)
        lbound++;
      else
        break;
    }
    for(long int k = Ds - 1; k >= 0; --k) {
      if(static_cast<int32_t>(c_max_arr[k]) < trim_thresh)
        rbound--;
      else
        break;
    }

    if(Dct < N && Dct < M) {
      Dl++; rbound++; Dmid = (Dct + 1) / 2.0;
    } else if(Dct >= N && Dct >= M) {
      Dl--; lbound--; Dmid = N - (Dct + 1) / 2.0;
    } else if(Dct >= N) {
      lbound--; Dmid = N - (Dct + 1) / 2.0;
    } else {
      rbound++; Dmid = (Dct + 1) / 2.0;
    }

    if(Dband > 0) {
      long int tlb = static_cast<long int>(ceil(Dmid - Dband));
      if(lbound < tlb) lbound = tlb;
      long int trb = static_cast<long int>(floor(Dmid + Dband));
      if(rbound > trb) rbound = trb;
    }

    if(lbound < 0) lbound = 0;
    if(rbound >= Dl) rbound = Dl - 1;
  }
  Dct--;

  TargetReached = false;
  if(Dct == N + M) {
    if((~m_o & OPTIMAL_BIT) || (m_o & SEQEND_BIT)) {
      TargetReached = true;
      FinishCt      = N + M;
      FinishCDi     = 0;
    } else if(FinishCt == Dct) {
      TargetReached = true;
    }
  } else if((m_o & SEQEND_BIT) && xFinishCt != 0) {
    FinishCt  = xFinishCt;
    FinishCDi = xFinishCDi;
  }
}

// 16-lane int32_t AVX-512 anti-diagonal engine for NUCLEOTIDE alignments (including FORCED_BIT)
template<bool DoTraceback, bool Forward>
__attribute__((target("avx512f,avx512bw,avx512vl")))
static void alignEngineNuc32AVX512
     (const char* A, const char* B, long int N, long int M,
      int break_len, int banding, unsigned int m_o,
      DiagonalMatrix& Diag,
      long int& FinishCt, long int& FinishCDi, bool& TargetReached)
{
  static constexpr int32_t MIN_S32  = -1000000000;
  static constexpr int32_t OPEN_GAP = -10;
  static constexpr int32_t CONT_GAP = -7;
  static constexpr long int Dir     = Forward ? 1 : -1;

  const int32_t max_diff = 3 * break_len;
  int32_t high_score  = MIN_S32;
  int32_t xhigh_score = MIN_S32;

  long int Dl         = 2;
  long int lbound     = 0;
  long int rbound     = 0;
  FinishCt            = 0;
  FinishCDi           = 0;
  long int xFinishCt  = 0;
  long int xFinishCDi = 0;

  double Dmid  = 0.5;
  double Dband = banding / 2.0;
  const long int L = N < M ? N : M;

  Diag.clear();
  {
    auto& D0 = Diag.s32[0];
    D0.ensure(1);
    D0.lbound  = lbound;
    D0.rbound  = rbound++;
    D0.del[0]  = MIN_S32;
    D0.ins[0]  = MIN_S32;
    D0.mat[0]  = 0;
    D0.maxv[0] = 0;
    if(DoTraceback) {
      Diag.diag_lbound.push_back(0);
      Diag.diag_offset.push_back(0);
      Diag.bt_pool.push_back(packBT(0, 0, START, MATCH));
    }
  }

  const __m512i v_open = _mm512_set1_epi32(OPEN_GAP);
  const __m512i v_cont = _mm512_set1_epi32(CONT_GAP);
  const __m512i v_good = _mm512_set1_epi32(3);
  const __m512i v_bad  = _mm512_set1_epi32(-7);
  const __m512i v_DEL  = _mm512_set1_epi32(DELETE);
  const __m512i v_INS  = _mm512_set1_epi32(INSERT);
  const __m512i v_MAT  = _mm512_set1_epi32(MATCH);
  const __m128i v_rev16 = _mm_setr_epi8(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
  const __m128i v_mask_upper = _mm_set1_epi8(static_cast<char>(0xDF));
  const __m128i v_A = _mm_set1_epi8('A');
  const __m128i v_C = _mm_set1_epi8('C');
  const __m128i v_G = _mm_set1_epi8('G');
  const __m128i v_T = _mm_set1_epi8('T');

  long int Dct;
  for(Dct = 1; Dct <= N + M && (Dct - FinishCt) <= break_len && lbound <= rbound; ++Dct) {
    const long int Ds = rbound - lbound + 1;
    auto& CurD = Diag.s32[Dct % 3];
    CurD.ensure(static_cast<size_t>(Ds));
    CurD.lbound = lbound;
    CurD.rbound = rbound;

    uint8_t* cur_bt = nullptr;
    if(DoTraceback) {
      Diag.diag_lbound.push_back(lbound);
      const size_t off = Diag.bt_pool.size();
      Diag.diag_offset.push_back(off);
      Diag.bt_pool.resize(off + static_cast<size_t>(Ds));
      cur_bt = Diag.bt_pool.data() + off;
    }

    int Iadj, Madj;
    if(Dct <= N) {
      Iadj = 0;
      Madj = -1;
    } else {
      Iadj = 1;
      Madj = (Dct == N + 1) ? 0 : 1;
    }
    const int Dadj = Iadj - 1;

    const auto& PrevD    = Diag.s32[(Dct - 1) % 3];
    const long int PDs   = PrevD.rbound - PrevD.lbound + 1;
    const long int pdi0  = lbound + Dadj - PrevD.lbound;

    const auto& PPrevD   = Diag.s32[(Dct >= 2 ? (Dct - 2) : 0) % 3];
    const long int PPDs  = (Dct >= 2) ? (PPrevD.rbound - PPrevD.lbound + 1) : 0;
    const long int ppdi0 = (Dct >= 2) ? (lbound + Madj - PPrevD.lbound) : 0;

    if(m_o & FORCED_BIT)
      high_score = MIN_S32;

    const int32_t* p_del_arr  = PrevD.del.data();
    const int32_t* p_ins_arr  = PrevD.ins.data();
    const int32_t* p_mat_arr  = PrevD.mat.data();
    const int32_t* pp_del_arr = PPrevD.del.data();
    const int32_t* pp_ins_arr = PPrevD.ins.data();
    const int32_t* pp_mat_arr = PPrevD.mat.data();

    int32_t* c_del_arr = CurD.del.data();
    int32_t* c_ins_arr = CurD.ins.data();
    int32_t* c_mat_arr = CurD.mat.data();
    int32_t* c_max_arr = CurD.maxv.data();

    const long int a0 = (Dct <= N ? (Dct - lbound) : (N - lbound)) * Dir;
    const long int b0 = (Dct <= N ? lbound : (Dct - N + lbound)) * Dir;

    auto do_scalar = [&](long int Di) {
      const long int pdi  = pdi0 + Di;
      const long int ppdi = ppdi0 + Di;

      int32_t dv = MIN_S32;
      int du = 0;
      if(pdi >= 0 && pdi < PDs) {
        du = scoreEdit32(p_del_arr[pdi] + CONT_GAP,
                         p_ins_arr[pdi] + OPEN_GAP,
                         p_mat_arr[pdi] + OPEN_GAP, dv);
      }

      int32_t iv = MIN_S32;
      int iu = 0;
      const long int pdi_ins = pdi + 1;
      if(pdi_ins >= 0 && pdi_ins < PDs) {
        iu = scoreEdit32(p_del_arr[pdi_ins] + OPEN_GAP,
                         p_ins_arr[pdi_ins] + CONT_GAP,
                         p_mat_arr[pdi_ins] + OPEN_GAP, iv);
      }

      int32_t mv = MIN_S32;
      int mu = 0;
      if(Dct >= 2 && ppdi >= 0 && ppdi < PPDs) {
        mu = scoreEdit32(pp_del_arr[ppdi], pp_ins_arr[ppdi], pp_mat_arr[ppdi], mv);
        mv += scoreMatchNuc(static_cast<unsigned char>(A[a0 - Di * Dir]),
                            static_cast<unsigned char>(B[b0 + Di * Dir]));
      }

      int32_t mxv;
      const int mxe = scoreEdit32(dv, iv, mv, mxv);
      c_del_arr[Di] = dv;
      c_ins_arr[Di] = iv;
      c_mat_arr[Di] = mv;
      c_max_arr[Di] = mxv;
      if(DoTraceback)
        cur_bt[Di] = packBT(du, iu, mu, mxe);
      return mxv;
    };

    int32_t diag_max = MIN_S32;
    long int v_start = Ds;
    long int v_end   = Ds;
    if(Dct >= 2 && Ds >= 16) {
      v_start = std::max<long int>(0, std::max<long int>(-pdi0, -ppdi0));
      v_end   = std::min<long int>(Ds, std::min<long int>(PDs - 1 - pdi0, PPDs - ppdi0));
      if(v_start > v_end) v_start = v_end = Ds;
    }

    long int Di = 0;
    for(; Di < v_start; ++Di) {
      int32_t v = do_scalar(Di);
      if(v > diag_max) diag_max = v;
    }

    __m512i v_dmax = _mm512_set1_epi32(diag_max);
    for(; Di + 16 <= v_end; Di += 16) {
      const long int pdi  = pdi0 + Di;
      const long int ppdi = ppdi0 + Di;

      __m512i pd_del = _mm512_add_epi32(_mm512_loadu_si512(p_del_arr + pdi), v_cont);
      __m512i pd_ins = _mm512_add_epi32(_mm512_loadu_si512(p_ins_arr + pdi), v_open);
      __m512i pd_mat = _mm512_add_epi32(_mm512_loadu_si512(p_mat_arr + pdi), v_open);
      __m512i d_m1   = _mm512_max_epi32(pd_del, pd_ins);
      __m512i v_dv   = _mm512_max_epi32(d_m1, pd_mat);

      __m512i pi_del = _mm512_add_epi32(_mm512_loadu_si512(p_del_arr + pdi + 1), v_open);
      __m512i pi_ins = _mm512_add_epi32(_mm512_loadu_si512(p_ins_arr + pdi + 1), v_cont);
      __m512i pi_mat = _mm512_add_epi32(_mm512_loadu_si512(p_mat_arr + pdi + 1), v_open);
      __m512i i_m1   = _mm512_max_epi32(pi_del, pi_ins);
      __m512i v_iv   = _mm512_max_epi32(i_m1, pi_mat);

      __m512i pm_del = _mm512_loadu_si512(pp_del_arr + ppdi);
      __m512i pm_ins = _mm512_loadu_si512(pp_ins_arr + ppdi);
      __m512i pm_mat = _mm512_loadu_si512(pp_mat_arr + ppdi);
      __m512i m_m1   = _mm512_max_epi32(pm_del, pm_ins);
      __m512i v_mv   = _mm512_max_epi32(m_m1, pm_mat);

      __m128i va, vb;
      if(Forward) {
        va = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(A + a0 - Di - 15)), v_rev16);
        vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(B + b0 + Di));
      } else {
        va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(A + a0 + Di));
        vb = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(B + b0 - Di - 15)), v_rev16);
      }
      __m128i ua      = _mm_and_si128(va, v_mask_upper);
      __m128i ub      = _mm_and_si128(vb, v_mask_upper);
      __mmask16 eq    = _mm_cmpeq_epi8_mask(ua, ub);
      __mmask16 acgt  = _mm_cmpeq_epi8_mask(ua, v_A) | _mm_cmpeq_epi8_mask(ua, v_C) |
                        _mm_cmpeq_epi8_mask(ua, v_G) | _mm_cmpeq_epi8_mask(ua, v_T);
      __m512i v_sc    = _mm512_mask_blend_epi32(eq & acgt, v_bad, v_good);
      v_mv = _mm512_add_epi32(v_mv, v_sc);

      __m512i c_m1  = _mm512_max_epi32(v_dv, v_iv);
      __m512i v_mxv = _mm512_max_epi32(c_m1, v_mv);
      v_dmax = _mm512_max_epi32(v_dmax, v_mxv);

      _mm512_storeu_si512(c_del_arr + Di, v_dv);
      _mm512_storeu_si512(c_ins_arr + Di, v_iv);
      _mm512_storeu_si512(c_mat_arr + Di, v_mv);
      _mm512_storeu_si512(c_max_arr + Di, v_mxv);

      if(DoTraceback) {
        __m512i d_c1 = _mm512_mask_blend_epi32(_mm512_cmpgt_epi32_mask(pd_del, pd_ins), v_INS, v_DEL);
        __m512i d_u  = _mm512_mask_blend_epi32(_mm512_cmpgt_epi32_mask(d_m1, pd_mat), v_MAT, d_c1);

        __m512i i_c1 = _mm512_mask_blend_epi32(_mm512_cmpgt_epi32_mask(pi_del, pi_ins), v_INS, v_DEL);
        __m512i i_u  = _mm512_mask_blend_epi32(_mm512_cmpgt_epi32_mask(i_m1, pi_mat), v_MAT, i_c1);

        __m512i m_c1 = _mm512_mask_blend_epi32(_mm512_cmpgt_epi32_mask(pm_del, pm_ins), v_INS, v_DEL);
        __m512i m_u  = _mm512_mask_blend_epi32(_mm512_cmpgt_epi32_mask(m_m1, pm_mat), v_MAT, m_c1);

        __m512i x_c1 = _mm512_mask_blend_epi32(_mm512_cmpgt_epi32_mask(v_dv, v_iv), v_INS, v_DEL);
        __m512i x_u  = _mm512_mask_blend_epi32(_mm512_cmpgt_epi32_mask(c_m1, v_mv), v_MAT, x_c1);

        __m512i bt32 = _mm512_or_si512(_mm512_or_si512(d_u, _mm512_slli_epi32(i_u, 2)),
                                       _mm512_or_si512(_mm512_slli_epi32(m_u, 4), _mm512_slli_epi32(x_u, 6)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(cur_bt + Di), _mm512_cvtepi32_epi8(bt32));
      }
    }
    {
      __m256i m256 = _mm256_max_epi32(_mm512_castsi512_si256(v_dmax), _mm512_extracti64x4_epi64(v_dmax, 1));
      __m128i m128 = _mm_max_epi32(_mm256_castsi256_si128(m256), _mm256_extracti128_si256(m256, 1));
      m128 = _mm_max_epi32(m128, _mm_srli_si128(m128, 8));
      m128 = _mm_max_epi32(m128, _mm_srli_si128(m128, 4));
      diag_max = _mm_cvtsi128_si32(m128);
    }

    for(; Di < Ds; ++Di) {
      int32_t v = do_scalar(Di);
      if(v > diag_max) diag_max = v;
    }

    if(diag_max >= high_score) {
      high_score = diag_max;
      FinishCt   = Dct;
      for(long int k = Ds - 1; k >= 0; --k) {
        if(c_max_arr[k] == diag_max) {
          FinishCDi = lbound + k;
          break;
        }
      }
    }

    if((m_o & SEQEND_BIT) && Dct >= L) {
      if(L == N) {
        if(lbound == 0 && c_max_arr[0] >= xhigh_score) {
          xhigh_score = c_max_arr[0];
          xFinishCt   = Dct;
          xFinishCDi  = 0;
        }
      } else {
        if(rbound == M && c_max_arr[M - lbound] >= xhigh_score) {
          xhigh_score = c_max_arr[M - lbound];
          xFinishCt   = Dct;
          xFinishCDi  = M;
        }
      }
    }

    const int64_t trim_thresh = static_cast<int64_t>(high_score) - max_diff;
    for(long int k = 0; k < Ds; ++k) {
      if(static_cast<int64_t>(c_max_arr[k]) < trim_thresh)
        lbound++;
      else
        break;
    }
    for(long int k = Ds - 1; k >= 0; --k) {
      if(static_cast<int64_t>(c_max_arr[k]) < trim_thresh)
        rbound--;
      else
        break;
    }

    if(Dct < N && Dct < M) {
      Dl++; rbound++; Dmid = (Dct + 1) / 2.0;
    } else if(Dct >= N && Dct >= M) {
      Dl--; lbound--; Dmid = N - (Dct + 1) / 2.0;
    } else if(Dct >= N) {
      lbound--; Dmid = N - (Dct + 1) / 2.0;
    } else {
      rbound++; Dmid = (Dct + 1) / 2.0;
    }

    if(Dband > 0) {
      long int tlb = static_cast<long int>(ceil(Dmid - Dband));
      if(lbound < tlb) lbound = tlb;
      long int trb = static_cast<long int>(floor(Dmid + Dband));
      if(rbound > trb) rbound = trb;
    }

    if(lbound < 0) lbound = 0;
    if(rbound >= Dl) rbound = Dl - 1;
  }
  Dct--;

  TargetReached = false;
  if(Dct == N + M) {
    if((~m_o & OPTIMAL_BIT) || (m_o & SEQEND_BIT)) {
      TargetReached = true;
      FinishCt      = N + M;
      FinishCDi     = 0;
    } else if(FinishCt == Dct) {
      TargetReached = true;
    }
  } else if((m_o & SEQEND_BIT) && xFinishCt != 0) {
    FinishCt  = xFinishCt;
    FinishCDi = xFinishCDi;
  }
}

// 16-lane int16_t AVX2 anti-diagonal engine for NUCLEOTIDE non-forced alignments
template<bool DoTraceback, bool Forward>
__attribute__((target("avx2")))
static void alignEngineNuc16AVX2
     (const char* A, const char* B, long int N, long int M,
      int break_len, int banding, unsigned int m_o,
      DiagonalMatrix& Diag,
      long int& FinishCt, long int& FinishCDi, bool& TargetReached)
{
  static constexpr int16_t MIN_S16  = -25000;
  static constexpr int16_t OPEN_GAP = -10;
  static constexpr int16_t CONT_GAP = -7;
  static constexpr int16_t GOOD_S   = 3;
  static constexpr int16_t BAD_S    = -7;
  static constexpr long int Dir     = Forward ? 1 : -1;

  int32_t high_score  = MIN_S16;
  int32_t xhigh_score = MIN_S16;
  const int32_t max_diff = 3 * break_len;

  long int Dl         = 2;
  long int lbound     = 0;
  long int rbound     = 0;
  FinishCt            = 0;
  FinishCDi           = 0;
  long int xFinishCt  = 0;
  long int xFinishCDi = 0;

  double Dmid  = 0.5;
  double Dband = banding / 2.0;
  const long int L = N < M ? N : M;

  Diag.clear();
  {
    auto& D0 = Diag.s16[0];
    D0.ensure(1);
    D0.lbound  = lbound;
    D0.rbound  = rbound++;
    D0.del[0]  = MIN_S16;
    D0.ins[0]  = MIN_S16;
    D0.mat[0]  = 0;
    D0.maxv[0] = 0;
    if(DoTraceback) {
      Diag.diag_lbound.push_back(0);
      Diag.diag_offset.push_back(0);
      Diag.bt_pool.push_back(packBT(0, 0, START, MATCH));
    }
  }

  const __m256i v_open = _mm256_set1_epi16(OPEN_GAP);
  const __m256i v_cont = _mm256_set1_epi16(CONT_GAP);
  const __m256i v_good = _mm256_set1_epi16(GOOD_S);
  const __m256i v_bad  = _mm256_set1_epi16(BAD_S);
  const __m256i v_DEL  = _mm256_set1_epi16(DELETE);
  const __m256i v_INS  = _mm256_set1_epi16(INSERT);
  const __m256i v_MAT  = _mm256_set1_epi16(MATCH);
  const __m128i v_rev16 = _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
  const __m128i v_mask_upper = _mm_set1_epi8(static_cast<char>(0xDF));
  const __m128i v_A = _mm_set1_epi8('A');
  const __m128i v_C = _mm_set1_epi8('C');
  const __m128i v_G = _mm_set1_epi8('G');
  const __m128i v_T = _mm_set1_epi8('T');

  long int Dct;
  for(Dct = 1; Dct <= N + M && (Dct - FinishCt) <= break_len && lbound <= rbound; ++Dct) {
    const long int Ds = rbound - lbound + 1;
    auto& CurD = Diag.s16[Dct % 3];
    CurD.ensure(static_cast<size_t>(Ds));
    CurD.lbound = lbound;
    CurD.rbound = rbound;

    uint8_t* cur_bt = nullptr;
    if(DoTraceback) {
      Diag.diag_lbound.push_back(lbound);
      const size_t off = Diag.bt_pool.size();
      Diag.diag_offset.push_back(off);
      Diag.bt_pool.resize(off + static_cast<size_t>(Ds));
      cur_bt = Diag.bt_pool.data() + off;
    }

    int Iadj, Madj;
    if(Dct <= N) {
      Iadj = 0;
      Madj = -1;
    } else {
      Iadj = 1;
      Madj = (Dct == N + 1) ? 0 : 1;
    }
    const int Dadj = Iadj - 1;

    const auto& PrevD    = Diag.s16[(Dct - 1) % 3];
    const long int PDs   = PrevD.rbound - PrevD.lbound + 1;
    const long int pdi0  = lbound + Dadj - PrevD.lbound;

    const auto& PPrevD   = Diag.s16[(Dct >= 2 ? (Dct - 2) : 0) % 3];
    const long int PPDs  = (Dct >= 2) ? (PPrevD.rbound - PPrevD.lbound + 1) : 0;
    const long int ppdi0 = (Dct >= 2) ? (lbound + Madj - PPrevD.lbound) : 0;

    const int16_t* p_del_arr  = PrevD.del.data();
    const int16_t* p_ins_arr  = PrevD.ins.data();
    const int16_t* p_mat_arr  = PrevD.mat.data();
    const int16_t* pp_del_arr = PPrevD.del.data();
    const int16_t* pp_ins_arr = PPrevD.ins.data();
    const int16_t* pp_mat_arr = PPrevD.mat.data();

    int16_t* c_del_arr = CurD.del.data();
    int16_t* c_ins_arr = CurD.ins.data();
    int16_t* c_mat_arr = CurD.mat.data();
    int16_t* c_max_arr = CurD.maxv.data();

    const long int a0 = (Dct <= N ? (Dct - lbound) : (N - lbound)) * Dir;
    const long int b0 = (Dct <= N ? lbound : (Dct - N + lbound)) * Dir;

    auto do_scalar = [&](long int Di) {
      const long int pdi  = pdi0 + Di;
      const long int ppdi = ppdi0 + Di;

      int16_t dv = MIN_S16;
      int du = 0;
      if(pdi >= 0 && pdi < PDs) {
        int16_t d0 = static_cast<int16_t>(std::max<int32_t>(-32768, int32_t(p_del_arr[pdi]) + CONT_GAP));
        int16_t i0 = static_cast<int16_t>(std::max<int32_t>(-32768, int32_t(p_ins_arr[pdi]) + OPEN_GAP));
        int16_t m0 = static_cast<int16_t>(std::max<int32_t>(-32768, int32_t(p_mat_arr[pdi]) + OPEN_GAP));
        du = scoreEdit16(d0, i0, m0, dv);
      }

      int16_t iv = MIN_S16;
      int iu = 0;
      const long int pdi_ins = pdi + 1;
      if(pdi_ins >= 0 && pdi_ins < PDs) {
        int16_t d0 = static_cast<int16_t>(std::max<int32_t>(-32768, int32_t(p_del_arr[pdi_ins]) + OPEN_GAP));
        int16_t i0 = static_cast<int16_t>(std::max<int32_t>(-32768, int32_t(p_ins_arr[pdi_ins]) + CONT_GAP));
        int16_t m0 = static_cast<int16_t>(std::max<int32_t>(-32768, int32_t(p_mat_arr[pdi_ins]) + OPEN_GAP));
        iu = scoreEdit16(d0, i0, m0, iv);
      }

      int16_t mv = MIN_S16;
      int mu = 0;
      if(Dct >= 2 && ppdi >= 0 && ppdi < PPDs) {
        mu = scoreEdit16(pp_del_arr[ppdi], pp_ins_arr[ppdi], pp_mat_arr[ppdi], mv);
        const int32_t sc = scoreMatchNuc(static_cast<unsigned char>(A[a0 - Di * Dir]),
                                         static_cast<unsigned char>(B[b0 + Di * Dir]));
        mv = static_cast<int16_t>(std::clamp<int32_t>(int32_t(mv) + sc, -32768, 32767));
      }

      int16_t mxv;
      const int mxe = scoreEdit16(dv, iv, mv, mxv);
      c_del_arr[Di] = dv;
      c_ins_arr[Di] = iv;
      c_mat_arr[Di] = mv;
      c_max_arr[Di] = mxv;
      if(DoTraceback)
        cur_bt[Di] = packBT(du, iu, mu, mxe);
      return mxv;
    };

    int16_t diag_max = MIN_S16;
    long int v_start = Ds;
    long int v_end   = Ds;
    if(Dct >= 2 && Ds >= 16) {
      v_start = std::max<long int>(0, std::max<long int>(-pdi0, -ppdi0));
      v_end   = std::min<long int>(Ds, std::min<long int>(PDs - 1 - pdi0, PPDs - ppdi0));
      if(v_start > v_end) v_start = v_end = Ds;
    }

    long int Di = 0;
    for(; Di < v_start; ++Di) {
      int16_t v = do_scalar(Di);
      if(v > diag_max) diag_max = v;
    }

    __m256i v_dmax = _mm256_set1_epi16(diag_max);
    for(; Di + 16 <= v_end; Di += 16) {
      const long int pdi  = pdi0 + Di;
      const long int ppdi = ppdi0 + Di;

      __m256i pd_del = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_del_arr + pdi)), v_cont);
      __m256i pd_ins = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_ins_arr + pdi)), v_open);
      __m256i pd_mat = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_mat_arr + pdi)), v_open);
      __m256i d_m1   = _mm256_max_epi16(pd_del, pd_ins);
      __m256i v_dv   = _mm256_max_epi16(d_m1, pd_mat);

      __m256i pi_del = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_del_arr + pdi + 1)), v_open);
      __m256i pi_ins = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_ins_arr + pdi + 1)), v_cont);
      __m256i pi_mat = _mm256_adds_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_mat_arr + pdi + 1)), v_open);
      __m256i i_m1   = _mm256_max_epi16(pi_del, pi_ins);
      __m256i v_iv   = _mm256_max_epi16(i_m1, pi_mat);

      __m256i pm_del = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pp_del_arr + ppdi));
      __m256i pm_ins = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pp_ins_arr + ppdi));
      __m256i pm_mat = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pp_mat_arr + ppdi));
      __m256i m_m1   = _mm256_max_epi16(pm_del, pm_ins);
      __m256i v_mv   = _mm256_max_epi16(m_m1, pm_mat);

      __m128i va, vb;
      if(Forward) {
        va = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(A + a0 - Di - 15)), v_rev16);
        vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(B + b0 + Di));
      } else {
        va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(A + a0 + Di));
        vb = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(B + b0 - Di - 15)), v_rev16);
      }
      __m128i ua      = _mm_and_si128(va, v_mask_upper);
      __m128i ub      = _mm_and_si128(vb, v_mask_upper);
      __m128i eq      = _mm_cmpeq_epi8(ua, ub);
      __m128i is_acgt = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(ua, v_A), _mm_cmpeq_epi8(ua, v_C)),
                                     _mm_or_si128(_mm_cmpeq_epi8(ua, v_G), _mm_cmpeq_epi8(ua, v_T)));
      __m128i mm8     = _mm_and_si128(eq, is_acgt);
      __m256i mm16    = _mm256_cvtepi8_epi16(mm8);
      __m256i v_sc    = _mm256_blendv_epi8(v_bad, v_good, mm16);
      v_mv = _mm256_adds_epi16(v_mv, v_sc);

      __m256i c_m1  = _mm256_max_epi16(v_dv, v_iv);
      __m256i v_mxv = _mm256_max_epi16(c_m1, v_mv);
      v_dmax = _mm256_max_epi16(v_dmax, v_mxv);

      _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_del_arr + Di), v_dv);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_ins_arr + Di), v_iv);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_mat_arr + Di), v_mv);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_max_arr + Di), v_mxv);

      if(DoTraceback) {
        __m256i d_c1 = _mm256_blendv_epi8(v_INS, v_DEL, _mm256_cmpgt_epi16(pd_del, pd_ins));
        __m256i d_u  = _mm256_blendv_epi8(v_MAT, d_c1, _mm256_cmpgt_epi16(d_m1, pd_mat));

        __m256i i_c1 = _mm256_blendv_epi8(v_INS, v_DEL, _mm256_cmpgt_epi16(pi_del, pi_ins));
        __m256i i_u  = _mm256_blendv_epi8(v_MAT, i_c1, _mm256_cmpgt_epi16(i_m1, pi_mat));

        __m256i m_c1 = _mm256_blendv_epi8(v_INS, v_DEL, _mm256_cmpgt_epi16(pm_del, pm_ins));
        __m256i m_u  = _mm256_blendv_epi8(v_MAT, m_c1, _mm256_cmpgt_epi16(m_m1, pm_mat));

        __m256i x_c1 = _mm256_blendv_epi8(v_INS, v_DEL, _mm256_cmpgt_epi16(v_dv, v_iv));
        __m256i x_u  = _mm256_blendv_epi8(v_MAT, x_c1, _mm256_cmpgt_epi16(c_m1, v_mv));

        __m256i bt16 = _mm256_or_si256(_mm256_or_si256(d_u, _mm256_slli_epi16(i_u, 2)),
                                       _mm256_or_si256(_mm256_slli_epi16(m_u, 4), _mm256_slli_epi16(x_u, 6)));
        __m128i lo = _mm256_castsi256_si128(bt16);
        __m128i hi = _mm256_extracti128_si256(bt16, 1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(cur_bt + Di), _mm_packus_epi16(lo, hi));
      }
    }
    {
      __m128i m128 = _mm_max_epi16(_mm256_castsi256_si128(v_dmax), _mm256_extracti128_si256(v_dmax, 1));
      m128 = _mm_max_epi16(m128, _mm_srli_si128(m128, 8));
      m128 = _mm_max_epi16(m128, _mm_srli_si128(m128, 4));
      m128 = _mm_max_epi16(m128, _mm_srli_si128(m128, 2));
      diag_max = static_cast<int16_t>(_mm_extract_epi16(m128, 0));
    }

    for(; Di < Ds; ++Di) {
      int16_t v = do_scalar(Di);
      if(v > diag_max) diag_max = v;
    }

    if(static_cast<int32_t>(diag_max) >= high_score) {
      high_score = diag_max;
      FinishCt   = Dct;
      for(long int k = Ds - 1; k >= 0; --k) {
        if(c_max_arr[k] == diag_max) {
          FinishCDi = lbound + k;
          break;
        }
      }
    }

    if((m_o & SEQEND_BIT) && Dct >= L) {
      if(L == N) {
        if(lbound == 0 && c_max_arr[0] >= xhigh_score) {
          xhigh_score = c_max_arr[0];
          xFinishCt   = Dct;
          xFinishCDi  = 0;
        }
      } else {
        if(rbound == M && c_max_arr[M - lbound] >= xhigh_score) {
          xhigh_score = c_max_arr[M - lbound];
          xFinishCt   = Dct;
          xFinishCDi  = M;
        }
      }
    }

    const int32_t trim_thresh = high_score - max_diff;
    for(long int k = 0; k < Ds; ++k) {
      if(static_cast<int32_t>(c_max_arr[k]) < trim_thresh)
        lbound++;
      else
        break;
    }
    for(long int k = Ds - 1; k >= 0; --k) {
      if(static_cast<int32_t>(c_max_arr[k]) < trim_thresh)
        rbound--;
      else
        break;
    }

    if(Dct < N && Dct < M) {
      Dl++; rbound++; Dmid = (Dct + 1) / 2.0;
    } else if(Dct >= N && Dct >= M) {
      Dl--; lbound--; Dmid = N - (Dct + 1) / 2.0;
    } else if(Dct >= N) {
      lbound--; Dmid = N - (Dct + 1) / 2.0;
    } else {
      rbound++; Dmid = (Dct + 1) / 2.0;
    }

    if(Dband > 0) {
      long int tlb = static_cast<long int>(ceil(Dmid - Dband));
      if(lbound < tlb) lbound = tlb;
      long int trb = static_cast<long int>(floor(Dmid + Dband));
      if(rbound > trb) rbound = trb;
    }

    if(lbound < 0) lbound = 0;
    if(rbound >= Dl) rbound = Dl - 1;
  }
  Dct--;

  TargetReached = false;
  if(Dct == N + M) {
    if((~m_o & OPTIMAL_BIT) || (m_o & SEQEND_BIT)) {
      TargetReached = true;
      FinishCt      = N + M;
      FinishCDi     = 0;
    } else if(FinishCt == Dct) {
      TargetReached = true;
    }
  } else if((m_o & SEQEND_BIT) && xFinishCt != 0) {
    FinishCt  = xFinishCt;
    FinishCDi = xFinishCDi;
  }
}

// 8-lane int32_t AVX2 anti-diagonal engine for NUCLEOTIDE alignments (including FORCED_BIT)
template<bool DoTraceback, bool Forward>
__attribute__((target("avx2")))
static void alignEngineNuc32AVX2
     (const char* A, const char* B, long int N, long int M,
      int break_len, int banding, unsigned int m_o,
      DiagonalMatrix& Diag,
      long int& FinishCt, long int& FinishCDi, bool& TargetReached)
{
  static constexpr int32_t MIN_S32  = -1000000000;
  static constexpr int32_t OPEN_GAP = -10;
  static constexpr int32_t CONT_GAP = -7;
  static constexpr long int Dir     = Forward ? 1 : -1;

  const int32_t max_diff = 3 * break_len;
  int32_t high_score  = MIN_S32;
  int32_t xhigh_score = MIN_S32;

  long int Dl         = 2;
  long int lbound     = 0;
  long int rbound     = 0;
  FinishCt            = 0;
  FinishCDi           = 0;
  long int xFinishCt  = 0;
  long int xFinishCDi = 0;

  double Dmid  = 0.5;
  double Dband = banding / 2.0;
  const long int L = N < M ? N : M;

  Diag.clear();
  {
    auto& D0 = Diag.s32[0];
    D0.ensure(1);
    D0.lbound  = lbound;
    D0.rbound  = rbound++;
    D0.del[0]  = MIN_S32;
    D0.ins[0]  = MIN_S32;
    D0.mat[0]  = 0;
    D0.maxv[0] = 0;
    if(DoTraceback) {
      Diag.diag_lbound.push_back(0);
      Diag.diag_offset.push_back(0);
      Diag.bt_pool.push_back(packBT(0, 0, START, MATCH));
    }
  }

  const __m256i v_open = _mm256_set1_epi32(OPEN_GAP);
  const __m256i v_cont = _mm256_set1_epi32(CONT_GAP);
  const __m256i v_good = _mm256_set1_epi32(3);
  const __m256i v_bad  = _mm256_set1_epi32(-7);
  const __m256i v_DEL  = _mm256_set1_epi32(DELETE);
  const __m256i v_INS  = _mm256_set1_epi32(INSERT);
  const __m256i v_MAT  = _mm256_set1_epi32(MATCH);
  const __m128i v_mask_upper = _mm_set1_epi8(static_cast<char>(0xDF));
  const __m128i v_A = _mm_set1_epi8('A');
  const __m128i v_C = _mm_set1_epi8('C');
  const __m128i v_G = _mm_set1_epi8('G');
  const __m128i v_T = _mm_set1_epi8('T');

  long int Dct;
  for(Dct = 1; Dct <= N + M && (Dct - FinishCt) <= break_len && lbound <= rbound; ++Dct) {
    const long int Ds = rbound - lbound + 1;
    auto& CurD = Diag.s32[Dct % 3];
    CurD.ensure(static_cast<size_t>(Ds));
    CurD.lbound = lbound;
    CurD.rbound = rbound;

    uint8_t* cur_bt = nullptr;
    if(DoTraceback) {
      Diag.diag_lbound.push_back(lbound);
      const size_t off = Diag.bt_pool.size();
      Diag.diag_offset.push_back(off);
      Diag.bt_pool.resize(off + static_cast<size_t>(Ds));
      cur_bt = Diag.bt_pool.data() + off;
    }

    int Iadj, Madj;
    if(Dct <= N) {
      Iadj = 0;
      Madj = -1;
    } else {
      Iadj = 1;
      Madj = (Dct == N + 1) ? 0 : 1;
    }
    const int Dadj = Iadj - 1;

    const auto& PrevD    = Diag.s32[(Dct - 1) % 3];
    const long int PDs   = PrevD.rbound - PrevD.lbound + 1;
    const long int pdi0  = lbound + Dadj - PrevD.lbound;

    const auto& PPrevD   = Diag.s32[(Dct >= 2 ? (Dct - 2) : 0) % 3];
    const long int PPDs  = (Dct >= 2) ? (PPrevD.rbound - PPrevD.lbound + 1) : 0;
    const long int ppdi0 = (Dct >= 2) ? (lbound + Madj - PPrevD.lbound) : 0;

    if(m_o & FORCED_BIT)
      high_score = MIN_S32;

    const int32_t* p_del_arr  = PrevD.del.data();
    const int32_t* p_ins_arr  = PrevD.ins.data();
    const int32_t* p_mat_arr  = PrevD.mat.data();
    const int32_t* pp_del_arr = PPrevD.del.data();
    const int32_t* pp_ins_arr = PPrevD.ins.data();
    const int32_t* pp_mat_arr = PPrevD.mat.data();

    int32_t* c_del_arr = CurD.del.data();
    int32_t* c_ins_arr = CurD.ins.data();
    int32_t* c_mat_arr = CurD.mat.data();
    int32_t* c_max_arr = CurD.maxv.data();

    const long int a0 = (Dct <= N ? (Dct - lbound) : (N - lbound)) * Dir;
    const long int b0 = (Dct <= N ? lbound : (Dct - N + lbound)) * Dir;

    auto do_scalar = [&](long int Di) {
      const long int pdi  = pdi0 + Di;
      const long int ppdi = ppdi0 + Di;

      int32_t dv = MIN_S32;
      int du = 0;
      if(pdi >= 0 && pdi < PDs) {
        du = scoreEdit32(p_del_arr[pdi] + CONT_GAP,
                         p_ins_arr[pdi] + OPEN_GAP,
                         p_mat_arr[pdi] + OPEN_GAP, dv);
      }

      int32_t iv = MIN_S32;
      int iu = 0;
      const long int pdi_ins = pdi + 1;
      if(pdi_ins >= 0 && pdi_ins < PDs) {
        iu = scoreEdit32(p_del_arr[pdi_ins] + OPEN_GAP,
                         p_ins_arr[pdi_ins] + CONT_GAP,
                         p_mat_arr[pdi_ins] + OPEN_GAP, iv);
      }

      int32_t mv = MIN_S32;
      int mu = 0;
      if(Dct >= 2 && ppdi >= 0 && ppdi < PPDs) {
        mu = scoreEdit32(pp_del_arr[ppdi], pp_ins_arr[ppdi], pp_mat_arr[ppdi], mv);
        mv += scoreMatchNuc(static_cast<unsigned char>(A[a0 - Di * Dir]),
                            static_cast<unsigned char>(B[b0 + Di * Dir]));
      }

      int32_t mxv;
      const int mxe = scoreEdit32(dv, iv, mv, mxv);
      c_del_arr[Di] = dv;
      c_ins_arr[Di] = iv;
      c_mat_arr[Di] = mv;
      c_max_arr[Di] = mxv;
      if(DoTraceback)
        cur_bt[Di] = packBT(du, iu, mu, mxe);
      return mxv;
    };

    int32_t diag_max = MIN_S32;
    long int v_start = Ds;
    long int v_end   = Ds;
    if(Dct >= 2 && Ds >= 8) {
      v_start = std::max<long int>(0, std::max<long int>(-pdi0, -ppdi0));
      v_end   = std::min<long int>(Ds, std::min<long int>(PDs - 1 - pdi0, PPDs - ppdi0));
      if(v_start > v_end) v_start = v_end = Ds;
    }

    long int Di = 0;
    for(; Di < v_start; ++Di) {
      int32_t v = do_scalar(Di);
      if(v > diag_max) diag_max = v;
    }

    __m256i v_dmax = _mm256_set1_epi32(diag_max);
    for(; Di + 8 <= v_end; Di += 8) {
      const long int pdi  = pdi0 + Di;
      const long int ppdi = ppdi0 + Di;

      __m256i pd_del = _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_del_arr + pdi)), v_cont);
      __m256i pd_ins = _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_ins_arr + pdi)), v_open);
      __m256i pd_mat = _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_mat_arr + pdi)), v_open);
      __m256i d_m1   = _mm256_max_epi32(pd_del, pd_ins);
      __m256i v_dv   = _mm256_max_epi32(d_m1, pd_mat);

      __m256i pi_del = _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_del_arr + pdi + 1)), v_open);
      __m256i pi_ins = _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_ins_arr + pdi + 1)), v_cont);
      __m256i pi_mat = _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_mat_arr + pdi + 1)), v_open);
      __m256i i_m1   = _mm256_max_epi32(pi_del, pi_ins);
      __m256i v_iv   = _mm256_max_epi32(i_m1, pi_mat);

      __m256i pm_del = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pp_del_arr + ppdi));
      __m256i pm_ins = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pp_ins_arr + ppdi));
      __m256i pm_mat = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pp_mat_arr + ppdi));
      __m256i m_m1   = _mm256_max_epi32(pm_del, pm_ins);
      __m256i v_mv   = _mm256_max_epi32(m_m1, pm_mat);

      uint64_t raw_a, raw_b;
      if(Forward) {
        std::memcpy(&raw_a, A + a0 - Di - 7, 8);
        raw_a = __builtin_bswap64(raw_a);
        std::memcpy(&raw_b, B + b0 + Di, 8);
      } else {
        std::memcpy(&raw_a, A + a0 + Di, 8);
        std::memcpy(&raw_b, B + b0 - Di - 7, 8);
        raw_b = __builtin_bswap64(raw_b);
      }
      __m128i va      = _mm_cvtsi64_si128(static_cast<long long>(raw_a));
      __m128i vb      = _mm_cvtsi64_si128(static_cast<long long>(raw_b));
      __m128i ua      = _mm_and_si128(va, v_mask_upper);
      __m128i ub      = _mm_and_si128(vb, v_mask_upper);
      __m128i eq      = _mm_cmpeq_epi8(ua, ub);
      __m128i is_acgt = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(ua, v_A), _mm_cmpeq_epi8(ua, v_C)),
                                     _mm_or_si128(_mm_cmpeq_epi8(ua, v_G), _mm_cmpeq_epi8(ua, v_T)));
      __m128i mm8     = _mm_and_si128(eq, is_acgt);
      __m256i mm32    = _mm256_cvtepi8_epi32(mm8);
      __m256i v_sc    = _mm256_blendv_epi8(v_bad, v_good, mm32);
      v_mv = _mm256_add_epi32(v_mv, v_sc);

      __m256i c_m1  = _mm256_max_epi32(v_dv, v_iv);
      __m256i v_mxv = _mm256_max_epi32(c_m1, v_mv);
      v_dmax = _mm256_max_epi32(v_dmax, v_mxv);

      _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_del_arr + Di), v_dv);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_ins_arr + Di), v_iv);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_mat_arr + Di), v_mv);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_max_arr + Di), v_mxv);

      if(DoTraceback) {
        __m256i d_c1 = _mm256_blendv_epi8(v_INS, v_DEL, _mm256_cmpgt_epi32(pd_del, pd_ins));
        __m256i d_u  = _mm256_blendv_epi8(v_MAT, d_c1, _mm256_cmpgt_epi32(d_m1, pd_mat));

        __m256i i_c1 = _mm256_blendv_epi8(v_INS, v_DEL, _mm256_cmpgt_epi32(pi_del, pi_ins));
        __m256i i_u  = _mm256_blendv_epi8(v_MAT, i_c1, _mm256_cmpgt_epi32(i_m1, pi_mat));

        __m256i m_c1 = _mm256_blendv_epi8(v_INS, v_DEL, _mm256_cmpgt_epi32(pm_del, pm_ins));
        __m256i m_u  = _mm256_blendv_epi8(v_MAT, m_c1, _mm256_cmpgt_epi32(m_m1, pm_mat));

        __m256i x_c1 = _mm256_blendv_epi8(v_INS, v_DEL, _mm256_cmpgt_epi32(v_dv, v_iv));
        __m256i x_u  = _mm256_blendv_epi8(v_MAT, x_c1, _mm256_cmpgt_epi32(c_m1, v_mv));

        __m256i bt32 = _mm256_or_si256(_mm256_or_si256(d_u, _mm256_slli_epi32(i_u, 2)),
                                       _mm256_or_si256(_mm256_slli_epi32(m_u, 4), _mm256_slli_epi32(x_u, 6)));
        __m128i lo32 = _mm256_castsi256_si128(bt32);
        __m128i hi32 = _mm256_extracti128_si256(bt32, 1);
        __m128i p16  = _mm_packus_epi32(lo32, hi32);
        __m128i p8   = _mm_packus_epi16(p16, p16);
        uint64_t out8 = static_cast<uint64_t>(_mm_cvtsi128_si64(p8));
        std::memcpy(cur_bt + Di, &out8, 8);
      }
    }
    {
      __m128i m128 = _mm_max_epi32(_mm256_castsi256_si128(v_dmax), _mm256_extracti128_si256(v_dmax, 1));
      m128 = _mm_max_epi32(m128, _mm_srli_si128(m128, 8));
      m128 = _mm_max_epi32(m128, _mm_srli_si128(m128, 4));
      diag_max = _mm_cvtsi128_si32(m128);
    }

    for(; Di < Ds; ++Di) {
      int32_t v = do_scalar(Di);
      if(v > diag_max) diag_max = v;
    }

    if(diag_max >= high_score) {
      high_score = diag_max;
      FinishCt   = Dct;
      for(long int k = Ds - 1; k >= 0; --k) {
        if(c_max_arr[k] == diag_max) {
          FinishCDi = lbound + k;
          break;
        }
      }
    }

    if((m_o & SEQEND_BIT) && Dct >= L) {
      if(L == N) {
        if(lbound == 0 && c_max_arr[0] >= xhigh_score) {
          xhigh_score = c_max_arr[0];
          xFinishCt   = Dct;
          xFinishCDi  = 0;
        }
      } else {
        if(rbound == M && c_max_arr[M - lbound] >= xhigh_score) {
          xhigh_score = c_max_arr[M - lbound];
          xFinishCt   = Dct;
          xFinishCDi  = M;
        }
      }
    }

    const int64_t trim_thresh = static_cast<int64_t>(high_score) - max_diff;
    for(long int k = 0; k < Ds; ++k) {
      if(static_cast<int64_t>(c_max_arr[k]) < trim_thresh)
        lbound++;
      else
        break;
    }
    for(long int k = Ds - 1; k >= 0; --k) {
      if(static_cast<int64_t>(c_max_arr[k]) < trim_thresh)
        rbound--;
      else
        break;
    }

    if(Dct < N && Dct < M) {
      Dl++; rbound++; Dmid = (Dct + 1) / 2.0;
    } else if(Dct >= N && Dct >= M) {
      Dl--; lbound--; Dmid = N - (Dct + 1) / 2.0;
    } else if(Dct >= N) {
      lbound--; Dmid = N - (Dct + 1) / 2.0;
    } else {
      rbound++; Dmid = (Dct + 1) / 2.0;
    }

    if(Dband > 0) {
      long int tlb = static_cast<long int>(ceil(Dmid - Dband));
      if(lbound < tlb) lbound = tlb;
      long int trb = static_cast<long int>(floor(Dmid + Dband));
      if(rbound > trb) rbound = trb;
    }

    if(lbound < 0) lbound = 0;
    if(rbound >= Dl) rbound = Dl - 1;
  }
  Dct--;

  TargetReached = false;
  if(Dct == N + M) {
    if((~m_o & OPTIMAL_BIT) || (m_o & SEQEND_BIT)) {
      TargetReached = true;
      FinishCt      = N + M;
      FinishCDi     = 0;
    } else if(FinishCt == Dct) {
      TargetReached = true;
    }
  } else if((m_o & SEQEND_BIT) && xFinishCt != 0) {
    FinishCt  = xFinishCt;
    FinishCDi = xFinishCDi;
  }
}

// 8-lane int16_t SSE4.1 anti-diagonal engine for NUCLEOTIDE non-forced alignments
template<bool DoTraceback, bool Forward>
__attribute__((target("sse4.1")))
static void alignEngineNuc16SSE41
     (const char* A, const char* B, long int N, long int M,
      int break_len, int banding, unsigned int m_o,
      DiagonalMatrix& Diag,
      long int& FinishCt, long int& FinishCDi, bool& TargetReached)
{
  static constexpr int16_t MIN_S16  = -25000;
  static constexpr int16_t OPEN_GAP = -10;
  static constexpr int16_t CONT_GAP = -7;
  static constexpr int16_t GOOD_S   = 3;
  static constexpr int16_t BAD_S    = -7;
  static constexpr long int Dir     = Forward ? 1 : -1;

  int32_t high_score  = MIN_S16;
  int32_t xhigh_score = MIN_S16;
  const int32_t max_diff = 3 * break_len;

  long int Dl         = 2;
  long int lbound     = 0;
  long int rbound     = 0;
  FinishCt            = 0;
  FinishCDi           = 0;
  long int xFinishCt  = 0;
  long int xFinishCDi = 0;

  double Dmid  = 0.5;
  double Dband = banding / 2.0;
  const long int L = N < M ? N : M;

  Diag.clear();
  {
    auto& D0 = Diag.s16[0];
    D0.ensure(1);
    D0.lbound  = lbound;
    D0.rbound  = rbound++;
    D0.del[0]  = MIN_S16;
    D0.ins[0]  = MIN_S16;
    D0.mat[0]  = 0;
    D0.maxv[0] = 0;
    if(DoTraceback) {
      Diag.diag_lbound.push_back(0);
      Diag.diag_offset.push_back(0);
      Diag.bt_pool.push_back(packBT(0, 0, START, MATCH));
    }
  }

  const __m128i v_open = _mm_set1_epi16(OPEN_GAP);
  const __m128i v_cont = _mm_set1_epi16(CONT_GAP);
  const __m128i v_good = _mm_set1_epi16(GOOD_S);
  const __m128i v_bad  = _mm_set1_epi16(BAD_S);
  const __m128i v_DEL  = _mm_set1_epi16(DELETE);
  const __m128i v_INS  = _mm_set1_epi16(INSERT);
  const __m128i v_MAT  = _mm_set1_epi16(MATCH);
  const __m128i v_mask_upper = _mm_set1_epi8(static_cast<char>(0xDF));
  const __m128i v_A = _mm_set1_epi8('A');
  const __m128i v_C = _mm_set1_epi8('C');
  const __m128i v_G = _mm_set1_epi8('G');
  const __m128i v_T = _mm_set1_epi8('T');

  long int Dct;
  for(Dct = 1; Dct <= N + M && (Dct - FinishCt) <= break_len && lbound <= rbound; ++Dct) {
    const long int Ds = rbound - lbound + 1;
    auto& CurD = Diag.s16[Dct % 3];
    CurD.ensure(static_cast<size_t>(Ds));
    CurD.lbound = lbound;
    CurD.rbound = rbound;

    uint8_t* cur_bt = nullptr;
    if(DoTraceback) {
      Diag.diag_lbound.push_back(lbound);
      const size_t off = Diag.bt_pool.size();
      Diag.diag_offset.push_back(off);
      Diag.bt_pool.resize(off + static_cast<size_t>(Ds));
      cur_bt = Diag.bt_pool.data() + off;
    }

    int Iadj, Madj;
    if(Dct <= N) {
      Iadj = 0;
      Madj = -1;
    } else {
      Iadj = 1;
      Madj = (Dct == N + 1) ? 0 : 1;
    }
    const int Dadj = Iadj - 1;

    const auto& PrevD    = Diag.s16[(Dct - 1) % 3];
    const long int PDs   = PrevD.rbound - PrevD.lbound + 1;
    const long int pdi0  = lbound + Dadj - PrevD.lbound;

    const auto& PPrevD   = Diag.s16[(Dct >= 2 ? (Dct - 2) : 0) % 3];
    const long int PPDs  = (Dct >= 2) ? (PPrevD.rbound - PPrevD.lbound + 1) : 0;
    const long int ppdi0 = (Dct >= 2) ? (lbound + Madj - PPrevD.lbound) : 0;

    const int16_t* p_del_arr  = PrevD.del.data();
    const int16_t* p_ins_arr  = PrevD.ins.data();
    const int16_t* p_mat_arr  = PrevD.mat.data();
    const int16_t* pp_del_arr = PPrevD.del.data();
    const int16_t* pp_ins_arr = PPrevD.ins.data();
    const int16_t* pp_mat_arr = PPrevD.mat.data();

    int16_t* c_del_arr = CurD.del.data();
    int16_t* c_ins_arr = CurD.ins.data();
    int16_t* c_mat_arr = CurD.mat.data();
    int16_t* c_max_arr = CurD.maxv.data();

    const long int a0 = (Dct <= N ? (Dct - lbound) : (N - lbound)) * Dir;
    const long int b0 = (Dct <= N ? lbound : (Dct - N + lbound)) * Dir;

    auto do_scalar = [&](long int Di) {
      const long int pdi  = pdi0 + Di;
      const long int ppdi = ppdi0 + Di;

      int16_t dv = MIN_S16;
      int du = 0;
      if(pdi >= 0 && pdi < PDs) {
        int16_t d0 = static_cast<int16_t>(std::max<int32_t>(-32768, int32_t(p_del_arr[pdi]) + CONT_GAP));
        int16_t i0 = static_cast<int16_t>(std::max<int32_t>(-32768, int32_t(p_ins_arr[pdi]) + OPEN_GAP));
        int16_t m0 = static_cast<int16_t>(std::max<int32_t>(-32768, int32_t(p_mat_arr[pdi]) + OPEN_GAP));
        du = scoreEdit16(d0, i0, m0, dv);
      }

      int16_t iv = MIN_S16;
      int iu = 0;
      const long int pdi_ins = pdi + 1;
      if(pdi_ins >= 0 && pdi_ins < PDs) {
        int16_t d0 = static_cast<int16_t>(std::max<int32_t>(-32768, int32_t(p_del_arr[pdi_ins]) + OPEN_GAP));
        int16_t i0 = static_cast<int16_t>(std::max<int32_t>(-32768, int32_t(p_ins_arr[pdi_ins]) + CONT_GAP));
        int16_t m0 = static_cast<int16_t>(std::max<int32_t>(-32768, int32_t(p_mat_arr[pdi_ins]) + OPEN_GAP));
        iu = scoreEdit16(d0, i0, m0, iv);
      }

      int16_t mv = MIN_S16;
      int mu = 0;
      if(Dct >= 2 && ppdi >= 0 && ppdi < PPDs) {
        mu = scoreEdit16(pp_del_arr[ppdi], pp_ins_arr[ppdi], pp_mat_arr[ppdi], mv);
        const int32_t sc = scoreMatchNuc(static_cast<unsigned char>(A[a0 - Di * Dir]),
                                         static_cast<unsigned char>(B[b0 + Di * Dir]));
        mv = static_cast<int16_t>(std::clamp<int32_t>(int32_t(mv) + sc, -32768, 32767));
      }

      int16_t mxv;
      const int mxe = scoreEdit16(dv, iv, mv, mxv);
      c_del_arr[Di] = dv;
      c_ins_arr[Di] = iv;
      c_mat_arr[Di] = mv;
      c_max_arr[Di] = mxv;
      if(DoTraceback)
        cur_bt[Di] = packBT(du, iu, mu, mxe);
      return mxv;
    };

    int16_t diag_max = MIN_S16;
    long int v_start = Ds;
    long int v_end   = Ds;
    if(Dct >= 2 && Ds >= 8) {
      v_start = std::max<long int>(0, std::max<long int>(-pdi0, -ppdi0));
      v_end   = std::min<long int>(Ds, std::min<long int>(PDs - 1 - pdi0, PPDs - ppdi0));
      if(v_start > v_end) v_start = v_end = Ds;
    }

    long int Di = 0;
    for(; Di < v_start; ++Di) {
      int16_t v = do_scalar(Di);
      if(v > diag_max) diag_max = v;
    }

    __m128i v_dmax = _mm_set1_epi16(diag_max);
    for(; Di + 8 <= v_end; Di += 8) {
      const long int pdi  = pdi0 + Di;
      const long int ppdi = ppdi0 + Di;

      __m128i pd_del = _mm_adds_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p_del_arr + pdi)), v_cont);
      __m128i pd_ins = _mm_adds_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p_ins_arr + pdi)), v_open);
      __m128i pd_mat = _mm_adds_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p_mat_arr + pdi)), v_open);
      __m128i d_m1   = _mm_max_epi16(pd_del, pd_ins);
      __m128i v_dv   = _mm_max_epi16(d_m1, pd_mat);

      __m128i pi_del = _mm_adds_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p_del_arr + pdi + 1)), v_open);
      __m128i pi_ins = _mm_adds_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p_ins_arr + pdi + 1)), v_cont);
      __m128i pi_mat = _mm_adds_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p_mat_arr + pdi + 1)), v_open);
      __m128i i_m1   = _mm_max_epi16(pi_del, pi_ins);
      __m128i v_iv   = _mm_max_epi16(i_m1, pi_mat);

      __m128i pm_del = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pp_del_arr + ppdi));
      __m128i pm_ins = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pp_ins_arr + ppdi));
      __m128i pm_mat = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pp_mat_arr + ppdi));
      __m128i m_m1   = _mm_max_epi16(pm_del, pm_ins);
      __m128i v_mv   = _mm_max_epi16(m_m1, pm_mat);

      uint64_t raw_a, raw_b;
      if(Forward) {
        std::memcpy(&raw_a, A + a0 - Di - 7, 8);
        raw_a = __builtin_bswap64(raw_a);
        std::memcpy(&raw_b, B + b0 + Di, 8);
      } else {
        std::memcpy(&raw_a, A + a0 + Di, 8);
        std::memcpy(&raw_b, B + b0 - Di - 7, 8);
        raw_b = __builtin_bswap64(raw_b);
      }
      __m128i va      = _mm_cvtsi64_si128(static_cast<long long>(raw_a));
      __m128i vb      = _mm_cvtsi64_si128(static_cast<long long>(raw_b));
      __m128i ua      = _mm_and_si128(va, v_mask_upper);
      __m128i ub      = _mm_and_si128(vb, v_mask_upper);
      __m128i eq      = _mm_cmpeq_epi8(ua, ub);
      __m128i is_acgt = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(ua, v_A), _mm_cmpeq_epi8(ua, v_C)),
                                     _mm_or_si128(_mm_cmpeq_epi8(ua, v_G), _mm_cmpeq_epi8(ua, v_T)));
      __m128i mm8     = _mm_and_si128(eq, is_acgt);
      __m128i mm16    = _mm_cvtepi8_epi16(mm8);
      __m128i v_sc    = _mm_blendv_epi8(v_bad, v_good, mm16);
      v_mv = _mm_adds_epi16(v_mv, v_sc);

      __m128i c_m1  = _mm_max_epi16(v_dv, v_iv);
      __m128i v_mxv = _mm_max_epi16(c_m1, v_mv);
      v_dmax = _mm_max_epi16(v_dmax, v_mxv);

      _mm_storeu_si128(reinterpret_cast<__m128i*>(c_del_arr + Di), v_dv);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(c_ins_arr + Di), v_iv);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(c_mat_arr + Di), v_mv);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(c_max_arr + Di), v_mxv);

      if(DoTraceback) {
        __m128i d_c1 = _mm_blendv_epi8(v_INS, v_DEL, _mm_cmpgt_epi16(pd_del, pd_ins));
        __m128i d_u  = _mm_blendv_epi8(v_MAT, d_c1, _mm_cmpgt_epi16(d_m1, pd_mat));

        __m128i i_c1 = _mm_blendv_epi8(v_INS, v_DEL, _mm_cmpgt_epi16(pi_del, pi_ins));
        __m128i i_u  = _mm_blendv_epi8(v_MAT, i_c1, _mm_cmpgt_epi16(i_m1, pi_mat));

        __m128i m_c1 = _mm_blendv_epi8(v_INS, v_DEL, _mm_cmpgt_epi16(pm_del, pm_ins));
        __m128i m_u  = _mm_blendv_epi8(v_MAT, m_c1, _mm_cmpgt_epi16(m_m1, pm_mat));

        __m128i x_c1 = _mm_blendv_epi8(v_INS, v_DEL, _mm_cmpgt_epi16(v_dv, v_iv));
        __m128i x_u  = _mm_blendv_epi8(v_MAT, x_c1, _mm_cmpgt_epi16(c_m1, v_mv));

        __m128i bt16 = _mm_or_si128(_mm_or_si128(d_u, _mm_slli_epi16(i_u, 2)),
                                    _mm_or_si128(_mm_slli_epi16(m_u, 4), _mm_slli_epi16(x_u, 6)));
        __m128i bt8  = _mm_packus_epi16(bt16, bt16);
        uint64_t out8 = static_cast<uint64_t>(_mm_cvtsi128_si64(bt8));
        std::memcpy(cur_bt + Di, &out8, 8);
      }
    }
    {
      __m128i m128 = v_dmax;
      m128 = _mm_max_epi16(m128, _mm_srli_si128(m128, 8));
      m128 = _mm_max_epi16(m128, _mm_srli_si128(m128, 4));
      m128 = _mm_max_epi16(m128, _mm_srli_si128(m128, 2));
      diag_max = static_cast<int16_t>(_mm_extract_epi16(m128, 0));
    }

    for(; Di < Ds; ++Di) {
      int16_t v = do_scalar(Di);
      if(v > diag_max) diag_max = v;
    }

    if(static_cast<int32_t>(diag_max) >= high_score) {
      high_score = diag_max;
      FinishCt   = Dct;
      for(long int k = Ds - 1; k >= 0; --k) {
        if(c_max_arr[k] == diag_max) {
          FinishCDi = lbound + k;
          break;
        }
      }
    }

    if((m_o & SEQEND_BIT) && Dct >= L) {
      if(L == N) {
        if(lbound == 0 && c_max_arr[0] >= xhigh_score) {
          xhigh_score = c_max_arr[0];
          xFinishCt   = Dct;
          xFinishCDi  = 0;
        }
      } else {
        if(rbound == M && c_max_arr[M - lbound] >= xhigh_score) {
          xhigh_score = c_max_arr[M - lbound];
          xFinishCt   = Dct;
          xFinishCDi  = M;
        }
      }
    }

    const int32_t trim_thresh = high_score - max_diff;
    for(long int k = 0; k < Ds; ++k) {
      if(static_cast<int32_t>(c_max_arr[k]) < trim_thresh)
        lbound++;
      else
        break;
    }
    for(long int k = Ds - 1; k >= 0; --k) {
      if(static_cast<int32_t>(c_max_arr[k]) < trim_thresh)
        rbound--;
      else
        break;
    }

    if(Dct < N && Dct < M) {
      Dl++; rbound++; Dmid = (Dct + 1) / 2.0;
    } else if(Dct >= N && Dct >= M) {
      Dl--; lbound--; Dmid = N - (Dct + 1) / 2.0;
    } else if(Dct >= N) {
      lbound--; Dmid = N - (Dct + 1) / 2.0;
    } else {
      rbound++; Dmid = (Dct + 1) / 2.0;
    }

    if(Dband > 0) {
      long int tlb = static_cast<long int>(ceil(Dmid - Dband));
      if(lbound < tlb) lbound = tlb;
      long int trb = static_cast<long int>(floor(Dmid + Dband));
      if(rbound > trb) rbound = trb;
    }

    if(lbound < 0) lbound = 0;
    if(rbound >= Dl) rbound = Dl - 1;
  }
  Dct--;

  TargetReached = false;
  if(Dct == N + M) {
    if((~m_o & OPTIMAL_BIT) || (m_o & SEQEND_BIT)) {
      TargetReached = true;
      FinishCt      = N + M;
      FinishCDi     = 0;
    } else if(FinishCt == Dct) {
      TargetReached = true;
    }
  } else if((m_o & SEQEND_BIT) && xFinishCt != 0) {
    FinishCt  = xFinishCt;
    FinishCDi = xFinishCDi;
  }
}

// 4-lane int32_t SSE4.1 anti-diagonal engine for NUCLEOTIDE alignments (including FORCED_BIT)
template<bool DoTraceback, bool Forward>
__attribute__((target("sse4.1")))
static void alignEngineNuc32SSE41
     (const char* A, const char* B, long int N, long int M,
      int break_len, int banding, unsigned int m_o,
      DiagonalMatrix& Diag,
      long int& FinishCt, long int& FinishCDi, bool& TargetReached)
{
  static constexpr int32_t MIN_S32  = -1000000000;
  static constexpr int32_t OPEN_GAP = -10;
  static constexpr int32_t CONT_GAP = -7;
  static constexpr long int Dir     = Forward ? 1 : -1;

  const int32_t max_diff = 3 * break_len;
  int32_t high_score  = MIN_S32;
  int32_t xhigh_score = MIN_S32;

  long int Dl         = 2;
  long int lbound     = 0;
  long int rbound     = 0;
  FinishCt            = 0;
  FinishCDi           = 0;
  long int xFinishCt  = 0;
  long int xFinishCDi = 0;

  double Dmid  = 0.5;
  double Dband = banding / 2.0;
  const long int L = N < M ? N : M;

  Diag.clear();
  {
    auto& D0 = Diag.s32[0];
    D0.ensure(1);
    D0.lbound  = lbound;
    D0.rbound  = rbound++;
    D0.del[0]  = MIN_S32;
    D0.ins[0]  = MIN_S32;
    D0.mat[0]  = 0;
    D0.maxv[0] = 0;
    if(DoTraceback) {
      Diag.diag_lbound.push_back(0);
      Diag.diag_offset.push_back(0);
      Diag.bt_pool.push_back(packBT(0, 0, START, MATCH));
    }
  }

  const __m128i v_open = _mm_set1_epi32(OPEN_GAP);
  const __m128i v_cont = _mm_set1_epi32(CONT_GAP);
  const __m128i v_good = _mm_set1_epi32(3);
  const __m128i v_bad  = _mm_set1_epi32(-7);
  const __m128i v_DEL  = _mm_set1_epi32(DELETE);
  const __m128i v_INS  = _mm_set1_epi32(INSERT);
  const __m128i v_MAT  = _mm_set1_epi32(MATCH);
  const __m128i v_mask_upper = _mm_set1_epi8(static_cast<char>(0xDF));
  const __m128i v_A = _mm_set1_epi8('A');
  const __m128i v_C = _mm_set1_epi8('C');
  const __m128i v_G = _mm_set1_epi8('G');
  const __m128i v_T = _mm_set1_epi8('T');

  long int Dct;
  for(Dct = 1; Dct <= N + M && (Dct - FinishCt) <= break_len && lbound <= rbound; ++Dct) {
    const long int Ds = rbound - lbound + 1;
    auto& CurD = Diag.s32[Dct % 3];
    CurD.ensure(static_cast<size_t>(Ds));
    CurD.lbound = lbound;
    CurD.rbound = rbound;

    uint8_t* cur_bt = nullptr;
    if(DoTraceback) {
      Diag.diag_lbound.push_back(lbound);
      const size_t off = Diag.bt_pool.size();
      Diag.diag_offset.push_back(off);
      Diag.bt_pool.resize(off + static_cast<size_t>(Ds));
      cur_bt = Diag.bt_pool.data() + off;
    }

    int Iadj, Madj;
    if(Dct <= N) {
      Iadj = 0;
      Madj = -1;
    } else {
      Iadj = 1;
      Madj = (Dct == N + 1) ? 0 : 1;
    }
    const int Dadj = Iadj - 1;

    const auto& PrevD    = Diag.s32[(Dct - 1) % 3];
    const long int PDs   = PrevD.rbound - PrevD.lbound + 1;
    const long int pdi0  = lbound + Dadj - PrevD.lbound;

    const auto& PPrevD   = Diag.s32[(Dct >= 2 ? (Dct - 2) : 0) % 3];
    const long int PPDs  = (Dct >= 2) ? (PPrevD.rbound - PPrevD.lbound + 1) : 0;
    const long int ppdi0 = (Dct >= 2) ? (lbound + Madj - PPrevD.lbound) : 0;

    if(m_o & FORCED_BIT)
      high_score = MIN_S32;

    const int32_t* p_del_arr  = PrevD.del.data();
    const int32_t* p_ins_arr  = PrevD.ins.data();
    const int32_t* p_mat_arr  = PrevD.mat.data();
    const int32_t* pp_del_arr = PPrevD.del.data();
    const int32_t* pp_ins_arr = PPrevD.ins.data();
    const int32_t* pp_mat_arr = PPrevD.mat.data();

    int32_t* c_del_arr = CurD.del.data();
    int32_t* c_ins_arr = CurD.ins.data();
    int32_t* c_mat_arr = CurD.mat.data();
    int32_t* c_max_arr = CurD.maxv.data();

    const long int a0 = (Dct <= N ? (Dct - lbound) : (N - lbound)) * Dir;
    const long int b0 = (Dct <= N ? lbound : (Dct - N + lbound)) * Dir;

    auto do_scalar = [&](long int Di) {
      const long int pdi  = pdi0 + Di;
      const long int ppdi = ppdi0 + Di;

      int32_t dv = MIN_S32;
      int du = 0;
      if(pdi >= 0 && pdi < PDs) {
        du = scoreEdit32(p_del_arr[pdi] + CONT_GAP,
                         p_ins_arr[pdi] + OPEN_GAP,
                         p_mat_arr[pdi] + OPEN_GAP, dv);
      }

      int32_t iv = MIN_S32;
      int iu = 0;
      const long int pdi_ins = pdi + 1;
      if(pdi_ins >= 0 && pdi_ins < PDs) {
        iu = scoreEdit32(p_del_arr[pdi_ins] + OPEN_GAP,
                         p_ins_arr[pdi_ins] + CONT_GAP,
                         p_mat_arr[pdi_ins] + OPEN_GAP, iv);
      }

      int32_t mv = MIN_S32;
      int mu = 0;
      if(Dct >= 2 && ppdi >= 0 && ppdi < PPDs) {
        mu = scoreEdit32(pp_del_arr[ppdi], pp_ins_arr[ppdi], pp_mat_arr[ppdi], mv);
        mv += scoreMatchNuc(static_cast<unsigned char>(A[a0 - Di * Dir]),
                            static_cast<unsigned char>(B[b0 + Di * Dir]));
      }

      int32_t mxv;
      const int mxe = scoreEdit32(dv, iv, mv, mxv);
      c_del_arr[Di] = dv;
      c_ins_arr[Di] = iv;
      c_mat_arr[Di] = mv;
      c_max_arr[Di] = mxv;
      if(DoTraceback)
        cur_bt[Di] = packBT(du, iu, mu, mxe);
      return mxv;
    };

    int32_t diag_max = MIN_S32;
    long int v_start = Ds;
    long int v_end   = Ds;
    if(Dct >= 2 && Ds >= 4) {
      v_start = std::max<long int>(0, std::max<long int>(-pdi0, -ppdi0));
      v_end   = std::min<long int>(Ds, std::min<long int>(PDs - 1 - pdi0, PPDs - ppdi0));
      if(v_start > v_end) v_start = v_end = Ds;
    }

    long int Di = 0;
    for(; Di < v_start; ++Di) {
      int32_t v = do_scalar(Di);
      if(v > diag_max) diag_max = v;
    }

    __m128i v_dmax = _mm_set1_epi32(diag_max);
    for(; Di + 4 <= v_end; Di += 4) {
      const long int pdi  = pdi0 + Di;
      const long int ppdi = ppdi0 + Di;

      __m128i pd_del = _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p_del_arr + pdi)), v_cont);
      __m128i pd_ins = _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p_ins_arr + pdi)), v_open);
      __m128i pd_mat = _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p_mat_arr + pdi)), v_open);
      __m128i d_m1   = _mm_max_epi32(pd_del, pd_ins);
      __m128i v_dv   = _mm_max_epi32(d_m1, pd_mat);

      __m128i pi_del = _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p_del_arr + pdi + 1)), v_open);
      __m128i pi_ins = _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p_ins_arr + pdi + 1)), v_cont);
      __m128i pi_mat = _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p_mat_arr + pdi + 1)), v_open);
      __m128i i_m1   = _mm_max_epi32(pi_del, pi_ins);
      __m128i v_iv   = _mm_max_epi32(i_m1, pi_mat);

      __m128i pm_del = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pp_del_arr + ppdi));
      __m128i pm_ins = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pp_ins_arr + ppdi));
      __m128i pm_mat = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pp_mat_arr + ppdi));
      __m128i m_m1   = _mm_max_epi32(pm_del, pm_ins);
      __m128i v_mv   = _mm_max_epi32(m_m1, pm_mat);

      uint32_t raw_a, raw_b;
      if(Forward) {
        std::memcpy(&raw_a, A + a0 - Di - 3, 4);
        raw_a = __builtin_bswap32(raw_a);
        std::memcpy(&raw_b, B + b0 + Di, 4);
      } else {
        std::memcpy(&raw_a, A + a0 + Di, 4);
        std::memcpy(&raw_b, B + b0 - Di - 3, 4);
        raw_b = __builtin_bswap32(raw_b);
      }
      __m128i va      = _mm_cvtsi32_si128(static_cast<int>(raw_a));
      __m128i vb      = _mm_cvtsi32_si128(static_cast<int>(raw_b));
      __m128i ua      = _mm_and_si128(va, v_mask_upper);
      __m128i ub      = _mm_and_si128(vb, v_mask_upper);
      __m128i eq      = _mm_cmpeq_epi8(ua, ub);
      __m128i is_acgt = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(ua, v_A), _mm_cmpeq_epi8(ua, v_C)),
                                     _mm_or_si128(_mm_cmpeq_epi8(ua, v_G), _mm_cmpeq_epi8(ua, v_T)));
      __m128i mm8     = _mm_and_si128(eq, is_acgt);
      __m128i mm32    = _mm_cvtepi8_epi32(mm8);
      __m128i v_sc    = _mm_blendv_epi8(v_bad, v_good, mm32);
      v_mv = _mm_add_epi32(v_mv, v_sc);

      __m128i c_m1  = _mm_max_epi32(v_dv, v_iv);
      __m128i v_mxv = _mm_max_epi32(c_m1, v_mv);
      v_dmax = _mm_max_epi32(v_dmax, v_mxv);

      _mm_storeu_si128(reinterpret_cast<__m128i*>(c_del_arr + Di), v_dv);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(c_ins_arr + Di), v_iv);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(c_mat_arr + Di), v_mv);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(c_max_arr + Di), v_mxv);

      if(DoTraceback) {
        __m128i d_c1 = _mm_blendv_epi8(v_INS, v_DEL, _mm_cmpgt_epi32(pd_del, pd_ins));
        __m128i d_u  = _mm_blendv_epi8(v_MAT, d_c1, _mm_cmpgt_epi32(d_m1, pd_mat));

        __m128i i_c1 = _mm_blendv_epi8(v_INS, v_DEL, _mm_cmpgt_epi32(pi_del, pi_ins));
        __m128i i_u  = _mm_blendv_epi8(v_MAT, i_c1, _mm_cmpgt_epi32(i_m1, pi_mat));

        __m128i m_c1 = _mm_blendv_epi8(v_INS, v_DEL, _mm_cmpgt_epi32(pm_del, pm_ins));
        __m128i m_u  = _mm_blendv_epi8(v_MAT, m_c1, _mm_cmpgt_epi32(m_m1, pm_mat));

        __m128i x_c1 = _mm_blendv_epi8(v_INS, v_DEL, _mm_cmpgt_epi32(v_dv, v_iv));
        __m128i x_u  = _mm_blendv_epi8(v_MAT, x_c1, _mm_cmpgt_epi32(c_m1, v_mv));

        __m128i bt32 = _mm_or_si128(_mm_or_si128(d_u, _mm_slli_epi32(i_u, 2)),
                                    _mm_or_si128(_mm_slli_epi32(m_u, 4), _mm_slli_epi32(x_u, 6)));
        __m128i p16  = _mm_packus_epi32(bt32, bt32);
        __m128i p8   = _mm_packus_epi16(p16, p16);
        uint32_t out4 = static_cast<uint32_t>(_mm_cvtsi128_si32(p8));
        std::memcpy(cur_bt + Di, &out4, 4);
      }
    }
    {
      __m128i m128 = v_dmax;
      m128 = _mm_max_epi32(m128, _mm_srli_si128(m128, 8));
      m128 = _mm_max_epi32(m128, _mm_srli_si128(m128, 4));
      diag_max = _mm_cvtsi128_si32(m128);
    }

    for(; Di < Ds; ++Di) {
      int32_t v = do_scalar(Di);
      if(v > diag_max) diag_max = v;
    }

    if(diag_max >= high_score) {
      high_score = diag_max;
      FinishCt   = Dct;
      for(long int k = Ds - 1; k >= 0; --k) {
        if(c_max_arr[k] == diag_max) {
          FinishCDi = lbound + k;
          break;
        }
      }
    }

    if((m_o & SEQEND_BIT) && Dct >= L) {
      if(L == N) {
        if(lbound == 0 && c_max_arr[0] >= xhigh_score) {
          xhigh_score = c_max_arr[0];
          xFinishCt   = Dct;
          xFinishCDi  = 0;
        }
      } else {
        if(rbound == M && c_max_arr[M - lbound] >= xhigh_score) {
          xhigh_score = c_max_arr[M - lbound];
          xFinishCt   = Dct;
          xFinishCDi  = M;
        }
      }
    }

    const int64_t trim_thresh = static_cast<int64_t>(high_score) - max_diff;
    for(long int k = 0; k < Ds; ++k) {
      if(static_cast<int64_t>(c_max_arr[k]) < trim_thresh)
        lbound++;
      else
        break;
    }
    for(long int k = Ds - 1; k >= 0; --k) {
      if(static_cast<int64_t>(c_max_arr[k]) < trim_thresh)
        rbound--;
      else
        break;
    }

    if(Dct < N && Dct < M) {
      Dl++; rbound++; Dmid = (Dct + 1) / 2.0;
    } else if(Dct >= N && Dct >= M) {
      Dl--; lbound--; Dmid = N - (Dct + 1) / 2.0;
    } else if(Dct >= N) {
      lbound--; Dmid = N - (Dct + 1) / 2.0;
    } else {
      rbound++; Dmid = (Dct + 1) / 2.0;
    }

    if(Dband > 0) {
      long int tlb = static_cast<long int>(ceil(Dmid - Dband));
      if(lbound < tlb) lbound = tlb;
      long int trb = static_cast<long int>(floor(Dmid + Dband));
      if(rbound > trb) rbound = trb;
    }

    if(lbound < 0) lbound = 0;
    if(rbound >= Dl) rbound = Dl - 1;
  }
  Dct--;

  TargetReached = false;
  if(Dct == N + M) {
    if((~m_o & OPTIMAL_BIT) || (m_o & SEQEND_BIT)) {
      TargetReached = true;
      FinishCt      = N + M;
      FinishCDi     = 0;
    } else if(FinishCt == Dct) {
      TargetReached = true;
    }
  } else if((m_o & SEQEND_BIT) && xFinishCt != 0) {
    FinishCt  = xFinishCt;
    FinishCDi = xFinishCDi;
  }
}
#endif // MUMMER_USE_X86_SIMD

// General 32-bit SoA anti-diagonal engine (with 4-lane int32x4_t NEON for NUCLEOTIDE,
// and fast scalar fallback for BLOSUM / non-ARM64). Handles all modes including FORCED_BIT.
template<bool DoTraceback, bool Forward, bool IsNucleotide>
static void alignEngine32
     (const char* A, const char* B, long int N, long int M,
      int break_len, int banding, int matrix_type, unsigned int m_o,
      DiagonalMatrix& Diag,
      long int& FinishCt, long int& FinishCDi, bool& TargetReached)
{
  static constexpr int32_t MIN_S32 = -1000000000;
  static constexpr long int Dir    = Forward ? 1 : -1;

  const int32_t open_gap = OPEN_GAP_SCORE[matrix_type];
  const int32_t cont_gap = CONT_GAP_SCORE[matrix_type];
  const int32_t max_diff = GOOD_SCORE[matrix_type] * break_len;

  int32_t high_score  = MIN_S32;
  int32_t xhigh_score = MIN_S32;

  long int Dl         = 2;
  long int lbound     = 0;
  long int rbound     = 0;
  FinishCt            = 0;
  FinishCDi           = 0;
  long int xFinishCt  = 0;
  long int xFinishCDi = 0;

  double Dmid  = 0.5;
  double Dband = banding / 2.0;
  const long int L = N < M ? N : M;

  Diag.clear();
  {
    auto& D0 = Diag.s32[0];
    D0.ensure(1);
    D0.lbound  = lbound;
    D0.rbound  = rbound++;
    D0.del[0]  = MIN_S32;
    D0.ins[0]  = MIN_S32;
    D0.mat[0]  = 0;
    D0.maxv[0] = 0;
    if(DoTraceback) {
      Diag.diag_lbound.push_back(0);
      Diag.diag_offset.push_back(0);
      Diag.bt_pool.push_back(packBT(0, 0, START, MATCH));
    }
  }

#if MUMMER_USE_NEON
  const int32x4_t v_open = vdupq_n_s32(open_gap);
  const int32x4_t v_cont = vdupq_n_s32(cont_gap);
  const int32x4_t v_good = vdupq_n_s32(3);
  const int32x4_t v_bad  = vdupq_n_s32(-7);
  const uint8x8_t v_mask_upper = vdup_n_u8(0xDF);
  const uint8x8_t v_A = vdup_n_u8('A');
  const uint8x8_t v_C = vdup_n_u8('C');
  const uint8x8_t v_G = vdup_n_u8('G');
  const uint8x8_t v_T = vdup_n_u8('T');
  const uint32x4_t v_DEL = vdupq_n_u32(DELETE);
  const uint32x4_t v_INS = vdupq_n_u32(INSERT);
  const uint32x4_t v_MAT = vdupq_n_u32(MATCH);
#endif

  long int Dct;
  for(Dct = 1; Dct <= N + M && (Dct - FinishCt) <= break_len && lbound <= rbound; ++Dct) {
    const long int Ds = rbound - lbound + 1;
    auto& CurD = Diag.s32[Dct % 3];
    CurD.ensure(static_cast<size_t>(Ds));
    CurD.lbound = lbound;
    CurD.rbound = rbound;

    uint8_t* cur_bt = nullptr;
    if(DoTraceback) {
      Diag.diag_lbound.push_back(lbound);
      const size_t off = Diag.bt_pool.size();
      Diag.diag_offset.push_back(off);
      Diag.bt_pool.resize(off + static_cast<size_t>(Ds));
      cur_bt = Diag.bt_pool.data() + off;
    }

    int Iadj, Madj;
    if(Dct <= N) {
      Iadj = 0;
      Madj = -1;
    } else {
      Iadj = 1;
      Madj = (Dct == N + 1) ? 0 : 1;
    }
    const int Dadj = Iadj - 1;

    const auto& PrevD   = Diag.s32[(Dct - 1) % 3];
    const long int PDs  = PrevD.rbound - PrevD.lbound + 1;
    const long int pdi0 = lbound + Dadj - PrevD.lbound;

    const auto& PPrevD   = Diag.s32[(Dct >= 2 ? (Dct - 2) : 0) % 3];
    const long int PPDs  = (Dct >= 2) ? (PPrevD.rbound - PPrevD.lbound + 1) : 0;
    const long int ppdi0 = (Dct >= 2) ? (lbound + Madj - PPrevD.lbound) : 0;

    if(m_o & FORCED_BIT)
      high_score = MIN_S32;

    const int32_t* p_del_arr  = PrevD.del.data();
    const int32_t* p_ins_arr  = PrevD.ins.data();
    const int32_t* p_mat_arr  = PrevD.mat.data();
    const int32_t* pp_del_arr = PPrevD.del.data();
    const int32_t* pp_ins_arr = PPrevD.ins.data();
    const int32_t* pp_mat_arr = PPrevD.mat.data();

    int32_t* c_del_arr = CurD.del.data();
    int32_t* c_ins_arr = CurD.ins.data();
    int32_t* c_mat_arr = CurD.mat.data();
    int32_t* c_max_arr = CurD.maxv.data();

    const long int a0 = (Dct <= N ? (Dct - lbound) : (N - lbound)) * Dir;
    const long int b0 = (Dct <= N ? lbound : (Dct - N + lbound)) * Dir;

    auto do_scalar = [&](long int Di) {
      const long int pdi  = pdi0 + Di;
      const long int ppdi = ppdi0 + Di;

      int32_t dv = MIN_S32;
      int du = 0;
      if(pdi >= 0 && pdi < PDs) {
        du = scoreEdit32(p_del_arr[pdi] + cont_gap,
                         p_ins_arr[pdi] + open_gap,
                         p_mat_arr[pdi] + open_gap, dv);
      }

      int32_t iv = MIN_S32;
      int iu = 0;
      const long int pdi_ins = pdi + 1;
      if(pdi_ins >= 0 && pdi_ins < PDs) {
        iu = scoreEdit32(p_del_arr[pdi_ins] + open_gap,
                         p_ins_arr[pdi_ins] + cont_gap,
                         p_mat_arr[pdi_ins] + open_gap, iv);
      }

      int32_t mv = MIN_S32;
      int mu = 0;
      if(Dct >= 2 && ppdi >= 0 && ppdi < PPDs) {
        mu = scoreEdit32(pp_del_arr[ppdi], pp_ins_arr[ppdi], pp_mat_arr[ppdi], mv);
        if(IsNucleotide)
          mv += scoreMatchNuc(static_cast<unsigned char>(A[a0 - Di * Dir]),
                              static_cast<unsigned char>(B[b0 + Di * Dir]));
        else
          mv += scoreMatchGeneric(matrix_type, A[a0 - Di * Dir], B[b0 + Di * Dir]);
      }

      int32_t mxv;
      const int mxe = scoreEdit32(dv, iv, mv, mxv);
      c_del_arr[Di] = dv;
      c_ins_arr[Di] = iv;
      c_mat_arr[Di] = mv;
      c_max_arr[Di] = mxv;
      if(DoTraceback)
        cur_bt[Di] = packBT(du, iu, mu, mxe);
      return mxv;
    };

    int32_t diag_max = MIN_S32;
    long int Di = 0;

#if MUMMER_USE_NEON
    if(IsNucleotide && Dct >= 2 && Ds >= 4) {
      long int v_start = std::max<long int>(0, std::max<long int>(-pdi0, -ppdi0));
      long int v_end   = std::min<long int>(Ds, std::min<long int>(PDs - 1 - pdi0, PPDs - ppdi0));
      if(v_start > v_end) v_start = v_end = Ds;

      for(; Di < v_start; ++Di) {
        int32_t v = do_scalar(Di);
        if(v > diag_max) diag_max = v;
      }

      int32x4_t v_dmax = vdupq_n_s32(diag_max);
      for(; Di + 4 <= v_end; Di += 4) {
        const long int pdi  = pdi0 + Di;
        const long int ppdi = ppdi0 + Di;

        int32x4_t pd_del = vaddq_s32(vld1q_s32(p_del_arr + pdi), v_cont);
        int32x4_t pd_ins = vaddq_s32(vld1q_s32(p_ins_arr + pdi), v_open);
        int32x4_t pd_mat = vaddq_s32(vld1q_s32(p_mat_arr + pdi), v_open);
        int32x4_t d_m1   = vmaxq_s32(pd_del, pd_ins);
        int32x4_t v_dv   = vmaxq_s32(d_m1, pd_mat);

        int32x4_t pi_del = vaddq_s32(vld1q_s32(p_del_arr + pdi + 1), v_open);
        int32x4_t pi_ins = vaddq_s32(vld1q_s32(p_ins_arr + pdi + 1), v_cont);
        int32x4_t pi_mat = vaddq_s32(vld1q_s32(p_mat_arr + pdi + 1), v_open);
        int32x4_t i_m1   = vmaxq_s32(pi_del, pi_ins);
        int32x4_t v_iv   = vmaxq_s32(i_m1, pi_mat);

        int32x4_t pm_del = vld1q_s32(pp_del_arr + ppdi);
        int32x4_t pm_ins = vld1q_s32(pp_ins_arr + ppdi);
        int32x4_t pm_mat = vld1q_s32(pp_mat_arr + ppdi);
        int32x4_t m_m1   = vmaxq_s32(pm_del, pm_ins);
        int32x4_t v_mv   = vmaxq_s32(m_m1, pm_mat);

        uint32_t raw_a, raw_b;
        if(Forward) {
          std::memcpy(&raw_a, A + a0 - Di - 3, 4);
          raw_a = __builtin_bswap32(raw_a);
          std::memcpy(&raw_b, B + b0 + Di, 4);
        } else {
          std::memcpy(&raw_a, A + a0 + Di, 4);
          std::memcpy(&raw_b, B + b0 - Di - 3, 4);
          raw_b = __builtin_bswap32(raw_b);
        }
        uint8x8_t va      = vreinterpret_u8_u32(vdup_n_u32(raw_a));
        uint8x8_t vb      = vreinterpret_u8_u32(vdup_n_u32(raw_b));
        uint8x8_t ua      = vand_u8(va, v_mask_upper);
        uint8x8_t ub      = vand_u8(vb, v_mask_upper);
        uint8x8_t eq      = vceq_u8(ua, ub);
        uint8x8_t is_acgt = vorr_u8(vorr_u8(vceq_u8(ua, v_A), vceq_u8(ua, v_C)),
                                    vorr_u8(vceq_u8(ua, v_G), vceq_u8(ua, v_T)));
        uint8x8_t mm8     = vand_u8(eq, is_acgt);
        int16x8_t mm16    = vmovl_s8(vreinterpret_s8_u8(mm8));
        uint32x4_t mm32   = vreinterpretq_u32_s32(vmovl_s16(vget_low_s16(mm16)));
        int32x4_t v_sc    = vbslq_s32(mm32, v_good, v_bad);
        v_mv = vaddq_s32(v_mv, v_sc);

        int32x4_t c_m1  = vmaxq_s32(v_dv, v_iv);
        int32x4_t v_mxv = vmaxq_s32(c_m1, v_mv);
        v_dmax = vmaxq_s32(v_dmax, v_mxv);

        vst1q_s32(c_del_arr + Di, v_dv);
        vst1q_s32(c_ins_arr + Di, v_iv);
        vst1q_s32(c_mat_arr + Di, v_mv);
        vst1q_s32(c_max_arr + Di, v_mxv);

        if(DoTraceback) {
          uint32x4_t d_c1 = vbslq_u32(vcgtq_s32(pd_del, pd_ins), v_DEL, v_INS);
          uint32x4_t d_u  = vbslq_u32(vcgtq_s32(d_m1, pd_mat), d_c1, v_MAT);

          uint32x4_t i_c1 = vbslq_u32(vcgtq_s32(pi_del, pi_ins), v_DEL, v_INS);
          uint32x4_t i_u  = vbslq_u32(vcgtq_s32(i_m1, pi_mat), i_c1, v_MAT);

          uint32x4_t m_c1 = vbslq_u32(vcgtq_s32(pm_del, pm_ins), v_DEL, v_INS);
          uint32x4_t m_u  = vbslq_u32(vcgtq_s32(m_m1, pm_mat), m_c1, v_MAT);

          uint32x4_t x_c1 = vbslq_u32(vcgtq_s32(v_dv, v_iv), v_DEL, v_INS);
          uint32x4_t x_u  = vbslq_u32(vcgtq_s32(c_m1, v_mv), x_c1, v_MAT);

          uint32x4_t bt32 = vorrq_u32(vorrq_u32(d_u, vshlq_n_u32(i_u, 2)),
                                      vorrq_u32(vshlq_n_u32(m_u, 4), vshlq_n_u32(x_u, 6)));
          uint16x4_t bt16 = vmovn_u32(bt32);
          uint8x8_t  bt8  = vmovn_u16(vcombine_u16(bt16, bt16));
          uint32_t out4   = vget_lane_u32(vreinterpret_u32_u8(bt8), 0);
          std::memcpy(cur_bt + Di, &out4, 4);
        }
      }
      diag_max = vmaxvq_s32(v_dmax);
    }
#endif

    for(; Di < Ds; ++Di) {
      int32_t v = do_scalar(Di);
      if(v > diag_max) diag_max = v;
    }

    if(diag_max >= high_score) {
      high_score = diag_max;
      FinishCt   = Dct;
      for(long int k = Ds - 1; k >= 0; --k) {
        if(c_max_arr[k] == diag_max) {
          FinishCDi = lbound + k;
          break;
        }
      }
    }

    if((m_o & SEQEND_BIT) && Dct >= L) {
      if(L == N) {
        if(lbound == 0 && c_max_arr[0] >= xhigh_score) {
          xhigh_score = c_max_arr[0];
          xFinishCt   = Dct;
          xFinishCDi  = 0;
        }
      } else {
        if(rbound == M && c_max_arr[M - lbound] >= xhigh_score) {
          xhigh_score = c_max_arr[M - lbound];
          xFinishCt   = Dct;
          xFinishCDi  = M;
        }
      }
    }

    // Trim hopeless diagonal nodes
    const int64_t trim_thresh = static_cast<int64_t>(high_score) - max_diff;
    for(long int k = 0; k < Ds; ++k) {
      if(static_cast<int64_t>(c_max_arr[k]) < trim_thresh)
        lbound++;
      else
        break;
    }
    for(long int k = Ds - 1; k >= 0; --k) {
      if(static_cast<int64_t>(c_max_arr[k]) < trim_thresh)
        rbound--;
      else
        break;
    }

    if(Dct < N && Dct < M) {
      Dl++; rbound++; Dmid = (Dct + 1) / 2.0;
    } else if(Dct >= N && Dct >= M) {
      Dl--; lbound--; Dmid = N - (Dct + 1) / 2.0;
    } else if(Dct >= N) {
      lbound--; Dmid = N - (Dct + 1) / 2.0;
    } else {
      rbound++; Dmid = (Dct + 1) / 2.0;
    }

    if(Dband > 0) {
      long int tlb = static_cast<long int>(ceil(Dmid - Dband));
      if(lbound < tlb) lbound = tlb;
      long int trb = static_cast<long int>(floor(Dmid + Dband));
      if(rbound > trb) rbound = trb;
    }

    if(lbound < 0) lbound = 0;
    if(rbound >= Dl) rbound = Dl - 1;
  }
  Dct--;

  TargetReached = false;
  if(Dct == N + M) {
    if((~m_o & OPTIMAL_BIT) || (m_o & SEQEND_BIT)) {
      TargetReached = true;
      FinishCt      = N + M;
      FinishCDi     = 0;
    } else if(FinishCt == Dct) {
      TargetReached = true;
    }
  } else if((m_o & SEQEND_BIT) && xFinishCt != 0) {
    FinishCt  = xFinishCt;
    FinishCDi = xFinishCDi;
  }
}

//------------------------------------------ Private Function Definitions ----//
bool aligner::_alignEngine
     (const char* A0, long int Astart, long int & Aend,
      const char* B0, long int Bstart, long int & Bend,
      std::vector<long int>& Delta, unsigned int m_o,
      DiagonalMatrix& Diag) const
{
  const char *A, *B;
  long int N, M;

  const bool forward = (m_o & DIRECTION_BIT) != 0;
  if(forward) {
    A = A0 + (Astart - 1);
    B = B0 + (Bstart - 1);
    N = Aend - Astart + 1;
    M = Bend - Bstart + 1;
  } else {
    A = A0 + (Astart + 1);
    B = B0 + (Bstart + 1);
    N = Astart - Aend + 1;
    M = Bstart - Bend + 1;
  }

  const bool do_tb  = (~m_o & SEARCH_BIT) != 0;
  const bool is_nuc = (_matrix_type == NUCLEOTIDE);
  long int FinishCt  = 0;
  long int FinishCDi = 0;
  bool TargetReached = false;

#if MUMMER_USE_NEON
  const bool use_s16 = is_nuc && !(m_o & FORCED_BIT) &&
                       std::min(N, M) <= 9000 && _break_len <= 1000;
  if(use_s16) {
    if(do_tb) {
      if(forward)
        alignEngineNuc16NEON<true, true>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
      else
        alignEngineNuc16NEON<true, false>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
    } else {
      if(forward)
        alignEngineNuc16NEON<false, true>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
      else
        alignEngineNuc16NEON<false, false>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
    }
  } else
#elif MUMMER_USE_X86_SIMD
  static const int x86_simd = detectX86Simd();
  const bool use_s16 = is_nuc && !(m_o & FORCED_BIT) &&
                       std::min(N, M) <= 9000 && _break_len <= 1000;
  if(is_nuc && x86_simd >= 3) {
    if(use_s16) {
      if(do_tb) {
        if(forward) alignEngineNuc16AVX512<true, true>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
        else        alignEngineNuc16AVX512<true, false>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
      } else {
        if(forward) alignEngineNuc16AVX512<false, true>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
        else        alignEngineNuc16AVX512<false, false>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
      }
    } else {
      if(do_tb) {
        if(forward) alignEngineNuc32AVX512<true, true>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
        else        alignEngineNuc32AVX512<true, false>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
      } else {
        if(forward) alignEngineNuc32AVX512<false, true>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
        else        alignEngineNuc32AVX512<false, false>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
      }
    }
  } else if(is_nuc && x86_simd >= 2) {
    if(use_s16) {
      if(do_tb) {
        if(forward) alignEngineNuc16AVX2<true, true>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
        else        alignEngineNuc16AVX2<true, false>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
      } else {
        if(forward) alignEngineNuc16AVX2<false, true>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
        else        alignEngineNuc16AVX2<false, false>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
      }
    } else {
      if(do_tb) {
        if(forward) alignEngineNuc32AVX2<true, true>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
        else        alignEngineNuc32AVX2<true, false>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
      } else {
        if(forward) alignEngineNuc32AVX2<false, true>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
        else        alignEngineNuc32AVX2<false, false>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
      }
    }
  } else if(is_nuc && x86_simd >= 1) {
    if(use_s16) {
      if(do_tb) {
        if(forward) alignEngineNuc16SSE41<true, true>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
        else        alignEngineNuc16SSE41<true, false>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
      } else {
        if(forward) alignEngineNuc16SSE41<false, true>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
        else        alignEngineNuc16SSE41<false, false>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
      }
    } else {
      if(do_tb) {
        if(forward) alignEngineNuc32SSE41<true, true>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
        else        alignEngineNuc32SSE41<true, false>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
      } else {
        if(forward) alignEngineNuc32SSE41<false, true>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
        else        alignEngineNuc32SSE41<false, false>(A, B, N, M, _break_len, _banding, m_o, Diag, FinishCt, FinishCDi, TargetReached);
      }
    }
  } else
#endif
  if(is_nuc) {
    if(do_tb) {
      if(forward)
        alignEngine32<true, true, true>(A, B, N, M, _break_len, _banding, _matrix_type, m_o, Diag, FinishCt, FinishCDi, TargetReached);
      else
        alignEngine32<true, false, true>(A, B, N, M, _break_len, _banding, _matrix_type, m_o, Diag, FinishCt, FinishCDi, TargetReached);
    } else {
      if(forward)
        alignEngine32<false, true, true>(A, B, N, M, _break_len, _banding, _matrix_type, m_o, Diag, FinishCt, FinishCDi, TargetReached);
      else
        alignEngine32<false, false, true>(A, B, N, M, _break_len, _banding, _matrix_type, m_o, Diag, FinishCt, FinishCDi, TargetReached);
    }
  } else {
    if(do_tb) {
      if(forward)
        alignEngine32<true, true, false>(A, B, N, M, _break_len, _banding, _matrix_type, m_o, Diag, FinishCt, FinishCDi, TargetReached);
      else
        alignEngine32<true, false, false>(A, B, N, M, _break_len, _banding, _matrix_type, m_o, Diag, FinishCt, FinishCDi, TargetReached);
    } else {
      if(forward)
        alignEngine32<false, true, false>(A, B, N, M, _break_len, _banding, _matrix_type, m_o, Diag, FinishCt, FinishCDi, TargetReached);
      else
        alignEngine32<false, false, false>(A, B, N, M, _break_len, _banding, _matrix_type, m_o, Diag, FinishCt, FinishCDi, TargetReached);
    }
  }

  //-- Set A/Bend to finish positions
  long int Aadj = FinishCt <= N ? FinishCt - FinishCDi - 1 : N - FinishCDi - 1;
  long int Badj = FinishCt <= N ? FinishCDi - 1 : FinishCt - N + FinishCDi - 1;
  if(!forward) {
    Aadj *= -1;
    Badj *= -1;
  }
  Aend = Astart + Aadj;
  Bend = Bstart + Badj;

  //-- If in forward alignment m_o, create the Delta information
  if(do_tb)
    generateDelta(Diag, FinishCt, FinishCDi, N, Delta);

  return TargetReached;
}

} // namespace sw_align
} // namespace mummer
