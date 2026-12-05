// Copyright (C) 2018-2026 The Simons Foundation, Inc. and the BIEST authors (see NOTICE)
// Author: Dhairya Malhotra
// SPDX-License-Identifier: Apache-2.0

#ifndef _SINGULAR_CORRECTION_HPP_
#define _SINGULAR_CORRECTION_HPP_

#include <algorithm>
#include <complex>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>

#include <biest/cached_fft.hpp>
#include <biest/kernel.hpp>
#include <biest/offsurface_op.hpp>
#include <biest/surface_op.hpp>
#include <sctl.hpp>

namespace biest {

/**
 * The interpolation of the surface to the polar grids of the singular quadrature: Lagrange interpolation at each
 * target, from its patch or from the grid upsampled by Fourier interpolation; Fourier interpolation for all the targets
 * at once; or, of those within the tolerance, the one of the least estimated time (see SingularCorrection::Setup()).
 */
enum class PolarInterp {
  Auto,
  Lagrange,
  Fourier
};

/**
 * The singular quadrature (see Singular quadrature in the documentation): the quadrature grid, the surface grid
 * upsampled upsample_t times in the toroidal direction and upsample_p times in the poloidal one; and at each target, the
 * partition of unity on the patch of that grid within patch_rad grid spacings of the target, and the polar grid on it,
 * of rad_nodes radii and ang_nodes angles. A value of zero is chosen from the tolerance and the anisotropy of the grid
 * (see SingularCorrection::QuadGrid() and SingularCorrection::QuadParams()); the two upsampling factors are given
 * together or not at all.
 *
 * The singular quadrature interpolates the density from the patch to the polar grid, or with interp_density_area the
 * density times the area element: more accurate when that product is the smoother of the two, as for a density that
 * contains the unit normal on a surface whose area element varies sharply; less accurate for a smooth density.
 * FieldPeriodBIOp resamples a density given on another grid to the quadrature grid in the same way with
 * interp_density_area: the density times the area element, divided by the area element on the quadrature grid.
 *
 * The surface is interpolated to the polar grids as interp gives (see PolarInterp), its Lagrange interpolation from the
 * grid upsampled interp_upsample times in each direction by Fourier interpolation, or with interp_upsample = 0 the
 * least factors, from 1 to 3 in each direction, at which it is within the tolerance (see SingularCorrection::Setup()).
 */
struct SingularQuadParams {
  sctl::Integer patch_rad = 0; ///< radius of the patch, in grid spacings: (2 patch_rad + 1)^2 grid points
  sctl::Integer rad_nodes = 0; ///< radial nodes of the polar grid
  sctl::Integer ang_nodes = 0; ///< angular nodes of the polar grid, an even number for principal values
  sctl::Integer upsample_t = 0; ///< toroidal upsampling factor of the quadrature grid
  sctl::Integer upsample_p = 0; ///< poloidal upsampling factor of the quadrature grid
  bool interp_density_area = false; ///< interpolate the density times the area element, instead of the density
  PolarInterp interp = PolarInterp::Auto; ///< interpolation of the surface to the polar grids
  sctl::Integer interp_upsample = 0; ///< upsampling factor of the grid for the Lagrange interpolation of the surface, 0: the least within the tolerance
};

namespace detail_singcorr {

  /**
   * Fourier interpolation of a surface, given on a periodic Nt x Np grid, to the points of the target grid (every
   * skip_t-th row and skip_p-th column of that grid) all shifted by the same offset, by one inverse FFT on the target
   * grid. For a surface of F field periods, with phi = 2 pi t / Nt for the grid row t, x + i y = w e^{i m phi}, where w
   * and z have only toroidal frequencies that are multiples of F, and are periodic in a field period: the FFTs are on
   * the first 1/F of the target grid. It holds the Fourier coefficients of the surface in scratch memory, and lives on
   * the stack.
   */
  template <class Real> class FourierShift {
    using Cplx = std::complex<Real>;

  public:

    /**
     * Set up the Fourier coefficients of the surface X (in SoA order), for the targets in the first Mt rows of the
     * target grid, for a surface of F field periods (see SingularCorrection::Setup()): F divides Nt / (skip_t Mt). Of
     * the coefficients of x + i y, those of the toroidal frequencies in the class modulo F of the largest one are used
     * (m in that class), and of those of z, the multiples of F.
     */
    FourierShift(const sctl::Vector<Real>& X, sctl::Long Nt, sctl::Long Np, sctl::Long skip_t, sctl::Long skip_p, sctl::Long Mt, sctl::Integer F);

    /**
     * Returns false if the surface has frequencies at the Nyquist frequencies of the grid, at which its interpolant is
     * not determined; Eval() is then not available.
     */
    bool Valid() const { return valid_; }

    /**
     * Returns the points of each inverse FFT.
     */
    sctl::Long GridPoints() const { return Me_ * Npg_; }

    /**
     * Returns the Fourier coefficients of each field.
     */
    sctl::Long Coefficients() const { return (2 * Kt_ + 1) * (2 * Kp_ + 1); }

    /**
     * For each of the Noff offsets j, of offset[2j] rows and offset[2j+1] columns of the Nt x Np grid, and each target
     * i from trg0 to trg1 (the index in the target grid, in row-major order), sets V[((i - trg0) * Noff + j) * 9 + c]
     * for c = 0 to 2 to the coordinates of the shifted point relative to the target, and for c = 3 to 8 to the
     * derivatives there with respect to the row and column of the Nt x Np grid, in the order of SurfaceOp::Grad2D().
     */
    void Eval(sctl::Iterator<Real> V, sctl::ConstIterator<Real> offset, sctl::Long Noff, const sctl::Vector<Real>& X, sctl::Long trg0, sctl::Long trg1) const;

  private:

    static sctl::Long Mod(const sctl::Long a, const sctl::Long n) { return ((a % n) + n) % n; }

    // The frequency, from -n/2 to n/2, of the index k of a transform of n points
    static sctl::Long Freq(const sctl::Long k, const sctl::Long n) { return (2 * k <= n ? k : k - n); }

    sctl::Long Nt_, Np_, skip_t_, skip_p_, Mt_;
    sctl::ScratchBuf<Real> C_; // the normalized complex Fourier coefficients of x + i y, and then of z
    sctl::Long Me_, Npg_; // the rows and columns of the first 1/F of the target grid
    sctl::Integer F_, m_;
    sctl::Long Kt_, Kp_; // the frequencies kept: k of w and z (of toroidal frequency F k) with |k| <= Kt, and |l| <= Kp
    bool valid_;
  };

  template <class Real> FourierShift<Real>::FourierShift(const sctl::Vector<Real>& X, const sctl::Long Nt, const sctl::Long Np, const sctl::Long skip_t, const sctl::Long skip_p, const sctl::Long Mt, const sctl::Integer F) : Nt_(Nt), Np_(Np), skip_t_(skip_t), skip_p_(skip_p), Mt_(Mt), C_(4 * Nt * Np), Me_(Nt / (skip_t * F)), Npg_(Np / skip_p), F_(F) {
    const sctl::Long N = Nt * Np;
    SCTL_ASSERT(X.Dim() == 3 * N && Nt % (skip_t * Mt) == 0 && Np % skip_p == 0 && F > 0 && (Nt / (skip_t * Mt)) % F == 0);

    const sctl::Integer Nthread = omp_get_max_threads();

    { // Set C_: the transforms of the rows and then of the columns of the two fields, B at a time by each thread, as in
      // surface_op.txx
      constexpr sctl::Long B = 8;
      const sctl::FFT<Real>& frow = detail_fft::CachedFFT<Real>(sctl::FFT_Type::C2C, B, Np);
      const sctl::FFT<Real>& fcol = detail_fft::CachedFFT<Real>(sctl::FFT_Type::C2C, B, Nt);
      sctl::omp_par::parallel_for((2 * Nt + B - 1) / B, [this,&X,&frow,Nt,Np,N](const sctl::Long b) { // rows r, of the field r / Nt
        sctl::ScratchBuf<Real> a_buf(B * Np * 2), c_buf(B * Np * 2);
        sctl::Vector<Real> a(a_buf), c(c_buf);
        for (sctl::Long i = 0; i < B; i++) {
          const sctl::Long r = b * B + i, t = r % Nt;
          for (sctl::Long l = 0; l < Np; l++) {
            a[(i * Np + l) * 2 + 0] = (r < Nt ? X[0 * N + t * Np + l] : (r < 2 * Nt ? X[2 * N + t * Np + l] : 0));
            a[(i * Np + l) * 2 + 1] = (r < Nt ? X[1 * N + t * Np + l] : 0);
          }
        }
        frow.Execute(a, c, false);
        for (sctl::Long i = 0; i < B && b * B + i < 2 * Nt; i++) {
          for (sctl::Long l = 0; l < 2 * Np; l++) C_[(b * B + i) * Np * 2 + l] = c[i * Np * 2 + l];
        }
      });
      const Real scale = 1 / (Real)N;
      sctl::omp_par::parallel_for((2 * Np + B - 1) / B, [this,&fcol,Nt,Np,scale](const sctl::Long b) { // columns q, of the field q / Np
        sctl::ScratchBuf<Real> a_buf(B * Nt * 2), c_buf(B * Nt * 2);
        sctl::Vector<Real> a(a_buf), c(c_buf);
        const auto index = [Nt,Np](const sctl::Long q, const sctl::Long t) { return ((q / Np * Nt + t) * Np + q % Np) * 2; };
        for (sctl::Long i = 0; i < B; i++) {
          const sctl::Long q = b * B + i;
          for (sctl::Long t = 0; t < Nt; t++) {
            a[(i * Nt + t) * 2 + 0] = (q < 2 * Np ? C_[index(q, t) + 0] : 0);
            a[(i * Nt + t) * 2 + 1] = (q < 2 * Np ? C_[index(q, t) + 1] : 0);
          }
        }
        fcol.Execute(a, c, false);
        for (sctl::Long i = 0; i < B && b * B + i < 2 * Np; i++) {
          for (sctl::Long t = 0; t < Nt; t++) {
            C_[index(b * B + i, t) + 0] = c[(i * Nt + t) * 2 + 0] * scale;
            C_[index(b * B + i, t) + 1] = c[(i * Nt + t) * 2 + 1] * scale;
          }
        }
      });
    }
    const auto abs2 = [this](const sctl::Long i) { return C_[2 * i] * C_[2 * i] + C_[2 * i + 1] * C_[2 * i + 1]; };

    // The largest coefficient of x + i y of each class of toroidal frequencies modulo F, and then of z; m_, the class
    // of the largest; and rounding errors: coefficients below 16 eps times the largest of their field (the largest
    // coefficient at frequencies of the grid that the surface does not have was 0.35 to 1.2 eps for grids of 4000 to
    // 3.2 million points)
    Real thrU, thrZ;
    {
      sctl::ScratchBuf<Real> part(Nthread * (F + 1)); // of the rows of each thread
      sctl::omp_par::parallel_for(Nthread, [&part,&abs2,Nthread,Nt,Np,N,F](const sctl::Long tid) {
        const sctl::Iterator<Real> c = part.begin() + tid * (F + 1);
        for (sctl::Integer r = 0; r <= F; r++) c[r] = 0;
        for (sctl::Long k = Nt * tid / Nthread; k < Nt * (tid + 1) / Nthread; k++) {
          const sctl::Long r = Mod(Freq(k, Nt), F);
          for (sctl::Long l = 0; l < Np; l++) {
            c[r] = std::max<Real>(c[r], abs2(k * Np + l));
            c[F] = std::max<Real>(c[F], abs2(N + k * Np + l));
          }
        }
      });
      sctl::ScratchBuf<Real> cls(F + 1);
      for (sctl::Integer r = 0; r <= F; r++) {
        cls[r] = 0;
        for (sctl::Integer tid = 0; tid < Nthread; tid++) cls[r] = std::max<Real>(cls[r], part[tid * (F + 1) + r]);
      }
      m_ = (sctl::Integer)(std::max_element(cls.begin(), cls.begin() + F) - cls.begin());
      const Real rel = 16 * sctl::machine_eps<Real>();
      thrU = cls[m_] * rel * rel;
      thrZ = cls[F] * rel * rel;
    }

    { // Set Kt_, Kp_, valid_: the band of the coefficients that are not rounding errors, of w and of z (of toroidal
      // frequency F k), none at the Nyquist frequencies
      sctl::ScratchBuf<sctl::Long> part(Nthread * 3); // Kt, Kp and valid of the rows of each thread
      sctl::omp_par::parallel_for(Nthread, [this,&part,&abs2,Nthread,Nt,Np,N,thrU,thrZ](const sctl::Long tid) {
        sctl::Long Kt = 0, Kp = 0, valid = 1;
        for (sctl::Long k = Nt * tid / Nthread; k < Nt * (tid + 1) / Nthread; k++) {
          const sctl::Long kt = Freq(k, Nt);
          for (sctl::Long l = 0; l < Np; l++) {
            const sctl::Long lp = Freq(l, Np);
            const bool w_kept = (Mod(kt - m_, F_) == 0 && abs2(k * Np + l) > thrU);
            const bool z_kept = (Mod(kt, F_) == 0 && abs2(N + k * Np + l) > thrZ);
            if (!w_kept && !z_kept) continue;
            if (2 * std::abs(kt) >= Nt || 2 * std::abs(lp) >= Np) valid = 0;
            if (w_kept) Kt = std::max<sctl::Long>(Kt, std::abs((kt - m_) / F_));
            if (z_kept) Kt = std::max<sctl::Long>(Kt, std::abs(kt / F_));
            Kp = std::max<sctl::Long>(Kp, std::abs(lp));
          }
        }
        part[tid * 3 + 0] = Kt;
        part[tid * 3 + 1] = Kp;
        part[tid * 3 + 2] = valid;
      });
      Kt_ = 0;
      Kp_ = 0;
      valid_ = true;
      for (sctl::Integer tid = 0; tid < Nthread; tid++) {
        Kt_ = std::max<sctl::Long>(Kt_, part[tid * 3 + 0]);
        Kp_ = std::max<sctl::Long>(Kp_, part[tid * 3 + 1]);
        valid_ = (valid_ && part[tid * 3 + 2]);
      }
    }
  }

  template <class Real> void FourierShift<Real>::Eval(const sctl::Iterator<Real> V, const sctl::ConstIterator<Real> offset, const sctl::Long Noff, const sctl::Vector<Real>& X, const sctl::Long trg0, const sctl::Long trg1) const {
    // The fields of each inverse FFT, for one offset: the shift of w from the target; the derivatives of w; the shift of
    // z with the derivative of z along the rows as its imaginary part (both real); and the derivative of z along the
    // columns
    constexpr sctl::Integer NF = 5;
    const sctl::Long M = Me_ * Npg_, Nk = 2 * Kt_ + 1, Nl = 2 * Kp_ + 1, N = Nt_ * Np_;
    SCTL_ASSERT(valid_ && 0 <= trg0 && trg0 <= trg1 && trg1 <= Mt_ * Npg_);
    const Real two_pi = 2 * sctl::const_pi<Real>();
    const sctl::FFT<Real>& ifft = detail_fft::CachedFFT<Real>(sctl::FFT_Type::C2C_INV, NF, Me_, Npg_);
    const auto expi = [](const Real a, Cplx& e, Cplx& em1) { // e^{i a} and e^{i a} - 1, the latter without cancellation
      const Real s = sctl::sin<Real>(a / 2);
      e = Cplx(sctl::cos<Real>(a), sctl::sin<Real>(a));
      em1 = Cplx(-2 * s * s, e.imag());
    };
    const auto get = [](const sctl::ConstIterator<Real> A, const sctl::Long i) { return Cplx(A[2 * i], A[2 * i + 1]); };

    // Of the toroidal frequency k - Kt: the rows in C_ of w and of z, and that of the FFT; of the poloidal frequency
    // l - Kp (none at or above the Nyquist frequency): the columns in C_ and in the FFT. The row is -1 for a frequency at
    // or above the Nyquist frequency of the Nt rows: at it, a rounding error (see Valid()); above it, an alias of a
    // frequency below it, whose coefficient is already counted.
    sctl::ScratchBuf<sctl::Long> kw(Nk), kz(Nk), kf(Nk), lc(Nl), lf(Nl);
    for (sctl::Long k = 0; k < Nk; k++) {
      const sctl::Long ktw = m_ + F_ * (k - Kt_), ktz = F_ * (k - Kt_);
      kw[k] = (2 * std::abs(ktw) < Nt_ ? Mod(ktw, Nt_) : -1);
      kz[k] = (2 * std::abs(ktz) < Nt_ ? Mod(ktz, Nt_) : -1);
      kf[k] = Mod(k - Kt_, Me_);
    }
    for (sctl::Long l = 0; l < Nl; l++) {
      lc[l] = Mod(l - Kp_, Np_);
      lf[l] = Mod(l - Kp_, Npg_);
    }

    sctl::ScratchBuf<Real> E0(2 * Mt_); // e^{i m phi} of the target rows
    for (sctl::Long r = 0; r < Mt_; r++) {
      const Real a = two_pi * m_ * (r * skip_t_) / Nt_;
      E0[2 * r + 0] = sctl::cos<Real>(a);
      E0[2 * r + 1] = sctl::sin<Real>(a);
    }

    const sctl::Integer Nthread = omp_get_max_threads();
    sctl::omp_par::parallel_for(Nthread, [this,Nthread,Noff,M,Nk,Nl,N,two_pi,&ifft,&expi,&get,&kw,&kz,&kf,&lc,&lf,&E0,offset,V,&X,trg0,trg1](const sctl::Long tid) {
      sctl::ScratchBuf<Real> Fin_buf(NF * M * 2), Fout_buf(NF * M * 2), ab(4 * (Nk + Nl));
      sctl::Vector<Real> Fin(Fin_buf), Fout(Fout_buf);
      const sctl::Iterator<Real> a = ab.begin(), am1 = a + 2 * Nk, b = am1 + 2 * Nk, bm1 = b + 2 * Nl;
      const auto set = [](const sctl::Iterator<Real> A, const sctl::Long i, const Cplx v) {
        A[2 * i + 0] = v.real();
        A[2 * i + 1] = v.imag();
      };
      const auto add = [&Fin,M](const sctl::Integer f, const sctl::Long i, const Cplx v) {
        Fin[2 * (f * M + i) + 0] += v.real();
        Fin[2 * (f * M + i) + 1] += v.imag();
      };
      const auto out = [&Fout,M](const sctl::Integer f, const sctl::Long i) { return Cplx(Fout[2 * (f * M + i)], Fout[2 * (f * M + i) + 1]); };
      for (sctl::Long j = Noff * tid / Nthread; j < Noff * (tid + 1) / Nthread; j++) {
        const Real dt = offset[2 * j], dp = offset[2 * j + 1];
        for (sctl::Long k = 0; k < Nk; k++) {
          Cplx e, em1;
          expi(two_pi * F_ * (k - Kt_) * dt / Nt_, e, em1);
          set(a, k, e);
          set(am1, k, em1);
        }
        for (sctl::Long l = 0; l < Nl; l++) {
          Cplx e, em1;
          expi(two_pi * (l - Kp_) * dp / Np_, e, em1);
          set(b, l, e);
          set(bm1, l, em1);
        }

        Fin = 0;
        for (sctl::Long k = 0; k < Nk; k++) {
          const Real kt = two_pi * F_ * (k - Kt_) / Nt_;
          const Cplx ak = get(a, k), am1k = get(am1, k);
          for (sctl::Long l = 0; l < Nl; l++) {
            const sctl::Long i = kf[k] * Npg_ + lf[l];
            const Real kp = two_pi * (l - Kp_) / Np_;
            const Cplx e = ak * get(b, l), em1 = am1k * get(b, l) + get(bm1, l);
            if (kw[k] >= 0) {
              const Cplx w = get(C_.begin(), kw[k] * Np_ + lc[l]), we = w * e;
              add(0, i, w * em1);
              add(1, i, Cplx(0, kt) * we);
              add(2, i, Cplx(0, kp) * we);
            }
            if (kz[k] >= 0) {
              const Cplx z = get(C_.begin(), N + kz[k] * Np_ + lc[l]), ze = z * e;
              add(3, i, z * em1 - kt * ze);
              add(4, i, Cplx(0, kp) * ze);
            }
          }
        }
        ifft.Execute(Fin, Fout, false);

        // x + i y = w e^{i m phi}: its shift e^{i m phi0} (e^{i m dphi} dw + (e^{i m dphi} - 1) w0), and its derivatives
        Cplx Ed, Edm1;
        expi(two_pi * m_ * dt / Nt_, Ed, Edm1);
        const Real mt = two_pi * m_ / Nt_;
        for (sctl::Long i = trg0; i < trg1; i++) {
          const sctl::Long g = (i / Npg_) * skip_t_ * Np_ + (i % Npg_) * skip_p_;
          const Cplx u0(X[0 * N + g], X[1 * N + g]), e0 = get(E0.begin(), i / Npg_), ee = e0 * Ed;
          const Cplx dw = out(0, i), wn = u0 * std::conj(e0) + dw;
          const Cplx du = ee * dw + Edm1 * u0, ut = (out(1, i) + Cplx(0, mt) * wn) * ee, up = out(2, i) * ee;
          const Cplx z = out(3, i);
          const sctl::Iterator<Real> v = V + ((i - trg0) * Noff + j) * 9;
          v[0] = du.real();
          v[1] = du.imag();
          v[2] = z.real();
          v[3] = ut.real();
          v[4] = up.real();
          v[5] = ut.imag();
          v[6] = up.imag();
          v[7] = z.imag();
          v[8] = out(4, i).real();
        }
      }
    });
  }

  /**
   * Fields on a periodic Nt x Np grid at the points of that grid upsampled Ut times along the columns and Up times along
   * the rows, by Fourier interpolation, on the rows Ut r0 to Ut (r0 + Nr) - 1 (modulo Ut Nt) of the upsampled grid. Of
   * field k, from in(k), an iterator to its values in row-major order: at the point of row Ut (r0 + i) + a and column
   * Up j + b, for a from 0 to Ut - 1 and b from 0 to Up - 1, its value times scal[k] at
   * Y[((k * Nr + i) * Ut + a) * ld + ext + Up j + b], with ld = Up Np + 2 ext and the rows extended periodically by ext
   * points at each end. For k < Ninc the value is in two parts: its value at row r0 + i and column j of the Nt x Np
   * grid, at field dof + k, and the difference, at field k, from the factors e^{i k.d} - 1 of the offset d of the point
   * from that one, so that it loses no digits.
   */
  template <class Real, class In> void UpsampleRows(const sctl::Iterator<Real> Y, const sctl::Long r0, const sctl::Long Nr, const sctl::Long ext, const In& in, const sctl::ConstIterator<Real> scal, const sctl::Integer dof, const sctl::Integer Ninc, const sctl::Long Nt, const sctl::Long Np, const sctl::Integer Ut, const sctl::Integer Up) {
    const sctl::Long Npf = Up * Np, ld = Npf + 2 * ext, Q = Np / 2 + 1, ldc = detail_surfop::PaddedCols(Q);
    const auto mod = [](const sctl::Long i, const sctl::Long n) { return ((i % n) + n) % n; };
    // e^{i theta} - 1 = (-2 sin^2(theta/2), sin theta), without the loss of digits of cos(theta) - 1; for the frequency
    // n/2 of an even n, whose coefficient stands for those of -n/2 and n/2 (halved, see SurfaceOp::Upsample()),
    // cos(theta) - 1
    const auto expm1 = [](const Real theta, const bool nyquist, Real& re, Real& im) {
      const Real s = sctl::sin<Real>(theta / 2);
      re = -2 * s * s;
      im = (nyquist ? 0 : sctl::sin<Real>(theta));
    };
    sctl::ScratchBuf<Real> A_buf(dof * Nt * ldc * 2); // the Fourier coefficients along the rows
    const sctl::Iterator<Real> A = A_buf.begin();
    detail_surfop::RowsR2C<Real>(dof * Nt, Np, Q, [&in,Nt,Np](const sctl::Long r) { return in(r / Nt) + (r % Nt) * Np; }, [A,ldc,Q](const sctl::Long r, const sctl::ConstIterator<Real> c) {
      for (sctl::Long q = 0; q < 2 * Q; q++) A[r * ldc * 2 + q] = c[q];
      for (sctl::Long q = 2 * Q; q < 2 * ldc; q++) A[r * ldc * 2 + q] = 0;
    });
    sctl::ScratchBuf<Real> E_buf(Up * Q * 2); // e^{i q 2 pi b / (Up Np)} - 1 of the column offset b and the frequency q
    const sctl::Iterator<Real> E = E_buf.begin();
    for (sctl::Integer b = 0; b < Up; b++) {
      for (sctl::Long q = 0; q < Q; q++) expm1(2 * sctl::const_pi<Real>() * q * b / (Up * Np), 2 * q == Np, E[(b * Q + q) * 2 + 0], E[(b * Q + q) * 2 + 1]);
    }
    // For each row offset a: the coefficients along the rows of the fields at the rows shifted by a, S, and of their
    // differences from the unshifted ones for the first Ninc, T; then their values at the column offsets b
    sctl::ScratchBuf<Real> S_buf(dof * Nr * ldc * 2), T_buf(Ninc * Nr * ldc * 2);
    const sctl::Iterator<Real> S = S_buf.begin(), T = T_buf.begin();
    sctl::ScratchBuf<Real> Ea_buf(Nt * 2); // e^{i f 2 pi a / (Ut Nt)} - 1 of the row offset a and the frequency f of t
    const sctl::Iterator<Real> Ea = Ea_buf.begin();
    const Real scale = 1 / (Real)(Nt * Np); // FFT is unnormalized
    for (sctl::Integer a = 0; a < Ut; a++) {
      for (sctl::Long t = 0; t < Nt; t++) expm1(2 * sctl::const_pi<Real>() * (2 * t <= Nt ? t : t - Nt) * a / (Ut * Nt), 2 * t == Nt, Ea[t * 2 + 0], Ea[t * 2 + 1]);
      const auto shift = [Ea,Nt,scale](const bool diff) {
        return [Ea,Nt,scale,diff](const sctl::Iterator<Real> c1, const sctl::ConstIterator<Real> c0, const sctl::Long) {
          for (sctl::Long t = 0; t < Nt; t++) {
            const Real re = Ea[t * 2 + 0] + (diff ? 0 : 1), im = Ea[t * 2 + 1];
            c1[t * 2 + 0] = scale * (c0[t * 2 + 0] * re - c0[t * 2 + 1] * im);
            c1[t * 2 + 1] = scale * (c0[t * 2 + 0] * im + c0[t * 2 + 1] * re);
          }
        };
      };
      detail_surfop::Columns<Real>(S, Nt, A, Nt, dof, ldc, Q, shift(false), r0, Nr);
      detail_surfop::Columns<Real>(T, Nt, A, Nt, Ninc, ldc, Q, shift(true), r0, Nr);
      // row (k Nr + i) Up + b of the transforms: field k, row i, column offset b
      detail_surfop::RowsC2R<Real>(dof * Nr * Up, Np, Q, [S,T,E,ldc,Q,Nr,Up,Ninc](const sctl::Long r, const sctl::Iterator<Real> c) {
        const sctl::Long ki = r / Up, b = r % Up;
        const bool diff = (ki / Nr < Ninc);
        for (sctl::Long q = 0; q < Q; q++) {
          const Real er = E[(b * Q + q) * 2 + 0] + (diff ? 0 : 1), ei = E[(b * Q + q) * 2 + 1];
          const Real sr = S[(ki * ldc + q) * 2 + 0], si = S[(ki * ldc + q) * 2 + 1];
          c[q * 2 + 0] = sr * er - si * ei + (diff ? T[(ki * ldc + q) * 2 + 0] : 0);
          c[q * 2 + 1] = sr * ei + si * er + (diff ? T[(ki * ldc + q) * 2 + 1] : 0);
        }
      }, [Y,scal,&mod,a,ld,ext,Npf,Np,Nr,Ut,Up](const sctl::Long r, const sctl::ConstIterator<Real> x) {
        const sctl::Long ki = r / Up, b = r % Up;
        const Real s = scal[ki / Nr];
        const sctl::Iterator<Real> y = Y + (ki * Ut + a) * ld + ext;
        const sctl::Long j0 = -((b + ext) / Up); // the column of the Nt x Np grid of the first point
        sctl::Long j = mod(j0, Np);
        for (sctl::Long J = b + Up * j0; J < Npf + ext; J += Up) {
          y[J] = s * x[j];
          if (++j == Np) j = 0;
        }
      });
    }
    sctl::omp_par::parallel_for(Ninc * Nr * Ut, [Y,&in,scal,&mod,r0,dof,Nr,Ut,Up,ld,ext,Npf,Nt,Np](const sctl::Long r) { // row a of row i of field k
      const sctl::Long k = r / (Nr * Ut), i = (r / Ut) % Nr;
      const sctl::ConstIterator<Real> x = in(k) + mod(r0 + i, Nt) * Np;
      const sctl::Iterator<Real> y = Y + (dof * Nr * Ut + r) * ld + ext;
      sctl::Long b = mod(-ext, Up), j = mod((-ext - b) / Up, Np); // column offset b from column j of the Nt x Np grid
      for (sctl::Long J = -ext; J < Npf + ext; J++) {
        y[J] = scal[k] * x[j];
        if (++b < Up) continue;
        b = 0;
        if (++j == Np) j = 0;
      }
    });
  }

}

/**
 * The singular-quadrature corrections at the targets on one surface: for each target, the weights on the patch of the
 * grid around it that, applied to a density, give the difference between the potential and its trapezoidal rule.
 *
 * @tparam HedgehogOrder 0 or 1 gives the principal value on the surface; a value in [2, 16] the one-sided limit from
 * the side opposite to the normal, by extrapolation from points off the surface (see FieldPeriodBIOp).
 */
template <class Real, sctl::Integer KDIM0, sctl::Integer KDIM1, sctl::Integer HedgehogOrder = 1> class SingularCorrection {
    static constexpr sctl::Integer COORD_DIM = 3;
    static constexpr sctl::Integer HedgehogOrder_ = (HedgehogOrder > 1 ? HedgehogOrder : 1);
    static constexpr sctl::Integer MAX_INTERP_ORDER = 16; // the order of the Lagrange interpolation, or the patch width when narrower
    static constexpr sctl::Integer MAX_INTERP_UPSAMPLE = 3; // the largest upsampling factor of the grid for the Lagrange interpolation of the surface that Setup() chooses
    static constexpr sctl::Integer UPSAMPLE_TRG_BLOCK = 8; // the targets interpolated together from the upsampled grid
    // The coarse nodes on the circles of the polar grid (see Precomp): enough for the angular frequencies to pi times the
    // radius in grid spacings, those of data that the grid resolves, and ANG_EXTRA more
    static constexpr sctl::Integer ANG_EXTRA = 6;

    using Vec = sctl::Vec<Real>;
    static constexpr sctl::Integer VecLen = Vec::Size();

    // The vectors of the interpolation between the patch and the polar grid, of order IORD (0: an order known only at
    // run time): the widest of at most VecLen values that divides IORD, so that the rows of a window are whole vectors
    // (4 values with AVX2 or 8 with AVX-512 for order 16), and 1 for IORD = 0.
    static constexpr sctl::Integer InterpVecLen(const sctl::Integer IORD) {
      sctl::Integer n = 1;
      while (IORD && 2 * n <= VecLen && IORD % (2 * n) == 0) n *= 2;
      return n;
    }

    // The precomputed tables of a quadrature, in sctl::Vector for its 64-byte alignment.
    //
    // The patch is the PATCH_DIM x PATCH_DIM grid points around the target, PATCH_DIM = 2 PATCH_RAD + 1, and the polar
    // grid has RAD_DIM radii and ANG_DIM angles. The data on the patch grid (the surface and the density) is
    // interpolated to Mc[i] equispaced angles on circle i of the polar grid, the coarse nodes, enough for data that the
    // grid resolves and an even number, so that they are symmetric under the rotation by pi as the polar nodes are (a
    // surface with stellarator symmetry then gives symmetric potentials); and then to the ANG_DIM angles of the polar
    // grid, which the kernel needs, by trigonometric interpolation: U holds, at U_dsp[i], the ANG_DIM x Mc[i] matrix of circle i, whose coarse nodes are Mc_dsp[i]
    // onwards of the Npc. Mc[i] = ANG_DIM when it would not be fewer: then the coarse nodes are those of the polar grid.
    //
    // The Lagrange weights from the patch grid to coarse node j are the products of 1D ones along the two directions of
    // the patch: W_G2P holds, for each node, the INTERP_ORDER weights a along the first direction and then the
    // INTERP_ORDER weights b along the second, of the window of the patch at I_G2P[j].
    //
    // The corrections of a target are KDIM1 rows of Kp values, the KDIM0 * Ngrid of the patch padded to whole vectors.
    struct Precomp {
      SingularQuadParams params;
      sctl::Integer PATCH_RAD, PATCH_DIM, INTERP_ORDER, RAD_DIM, ANG_DIM, ANGp;
      sctl::Long Ngrid, Npolar, Npc, Kp, WorkBuffSize;
      sctl::Vector<Real> qx, qw;
      sctl::Vector<Real> Gpou_, Ppou_;
      sctl::Vector<sctl::Integer> Mc;
      sctl::Vector<sctl::Long> Mc_dsp, U_dsp;
      sctl::Vector<Real> U;
      sctl::Vector<sctl::Long> I_G2P;
      sctl::Vector<Real> W_G2P;
      sctl::Vector<Real> HedgehogWts_;
      explicit Precomp(const SingularQuadParams& params);
    };

    // The surface on the grid upsampled Ut times in the toroidal direction and Up times in the poloidal one, for the
    // Lagrange interpolation to the coarse nodes (see Setup()), on the rows of the upsampled grid around the local
    // targets, ld_row apart, the point of row t and column p of the surface grid at Point(t, p): its 12 fields, ld_field
    // apart, the coordinates as their differences from those at the nearest point of the surface grid at lower indices,
    // the derivatives per grid spacing of the surface grid, and the coordinates at that point (see
    // detail_singcorr::UpsampleRows()); and the window of the interpolation to coarse node j at I[j] from the point of
    // its target, and its weights W (as in Precomp), the coarse nodes in the order of their windows.
    struct Upsampled {
      sctl::Integer Ut, Up;
      sctl::Long Nt, t0, row0, col0, ld_row, ld_field; // row t0 of the surface grid is the row row0 of Y
      sctl::ConstIterator<Real> Y;
      sctl::ConstIterator<sctl::Long> I, order;
      sctl::ConstIterator<Real> W;
      sctl::ConstIterator<Real> Point(const sctl::Long t, const sctl::Long p) const { return Y + (Ut * ((t - t0 + Nt) % Nt) + row0) * ld_row + col0 + Up * p; }
    };

  public:

    /**
     * Constructor.
     *
     * @param comm the communicator: the targets are divided among the processes, and every process holds all the data.
     */
    explicit SingularCorrection(const sctl::Comm& comm = sctl::Comm::Self());

    /**
     * Returns the order of the Lagrange interpolation of the data on the patch to the polar grid, for the patch radius
     * patch_rad.
     */
    static constexpr sctl::Integer InterpOrder(const sctl::Integer patch_rad) { return std::min<sctl::Integer>(2 * patch_rad + 1, MAX_INTERP_ORDER); }

    /**
     * Returns the quadrature for the tolerance tol on a grid of anisotropy cond (see GridAnisotropy()).
     */
    static SingularQuadParams QuadParams(const Real tol, const Real cond);

    /**
     * Returns the anisotropy of a surface grid: the largest, over the grid points, ratio of the singular values of the
     * Jacobian of the surface with respect to the grid indices, for the derivatives dX of the surface on an Nt x Np
     * grid (in the order of SurfaceOp::Grad2D()). With gNt and gNp, that of a gNt x gNp grid of the surface, from dX:
     * it depends only on the ratio gNt / gNp.
     */
    static Real GridAnisotropy(const sctl::Vector<Real>& dX, const sctl::Long Nt, const sctl::Long Np, const Real gNt = 0, const Real gNp = 0);

    /**
     * Returns the dimensions qNt x qNp of the quadrature grid of a surface for the tolerance tol: of the grids whose
     * dimensions are multiples of mt and mp, at least twice dNt and dNp (the grid of the surface and the densities),
     * on which the patch of the quadrature fits (quad.patch_rad, or that of QuadParams() for tol and the anisotropy of
     * the grid) and whose anisotropy is at most max(6, 1.1 c), for the least anisotropy c of a grid of the surface,
     * the one of the fewest points, and then of the least anisotropy. With quad.upsample_t and quad.upsample_p, the
     * grid of those multiples of mt and mp. dX are the derivatives of the surface on an Nt x Np grid (see
     * GridAnisotropy()).
     */
    static void QuadGrid(sctl::Long& qNt, sctl::Long& qNp, const sctl::Vector<Real>& dX, const sctl::Long Nt, const sctl::Long Np, const Real tol, const SingularQuadParams& quad, const sctl::Long dNt, const sctl::Long dNp, const sctl::Long mt, const sctl::Long mp);

    /**
     * Set up the corrections at the targets, in the memory of the earlier setup when it is no larger.
     *
     * @param[in] params the quadrature at the targets, every value given but interp_upsample (the upsampling factors
     * of the quadrature grid are not used). Fourier interpolation of the surface to the polar grids (see PolarInterp)
     * needs targets that are every st-th row and sp-th column of the first rows of their grid, and a surface without
     * frequencies at the Nyquist frequencies of its grid; else the Lagrange interpolation is used.
     *
     * @param[in] skip_t, skip_p the targets are on the grid of every skip_t-th point of the surface grid in the
     * toroidal direction and every skip_p-th in the poloidal one.
     *
     * @param[in] Nt, Np the dimensions of the surface grid.
     *
     * @param[in] Xsrc the surface on the Nt x Np grid.
     *
     * @param[in] dXsrc its derivatives (see SurfaceOp::Grad2D()).
     *
     * @param[in] ker the kernel function.
     *
     * @param[in] normal_orient the orientation of the normal, 1 or -1 (see SurfaceOp::SurfNormalAreaElem()).
     *
     * @param[in] trg_idx the targets: indices of points of the (Nt/skip_t) x (Np/skip_p) grid.
     *
     * @param[in] NFP the field periods of the surface: it is invariant under the rotation by 2 pi / NFP about the
     * z-axis that maps the grid row t to row t + Nt / NFP. Fourier interpolation uses them if the targets are on the
     * first 1/NFP of their grid, or a fraction of it.
     *
     * @param[in] tol the tolerance of the interpolation of the surface to the polar grids, for the choice of the
     * upsampling factors of its Lagrange interpolation when params.interp_upsample is 0; without it (tol = 0), they
     * are 1.
     */
    void Setup(const SingularQuadParams& params, sctl::Long skip_t, sctl::Long skip_p, sctl::Long Nt, sctl::Long Np, const sctl::Vector<Real>& Xsrc, const sctl::Vector<Real>& dXsrc, const KernelFunction<Real,COORD_DIM,KDIM0,KDIM1>& ker, Real normal_orient, const sctl::Vector<sctl::Long>& trg_idx, sctl::Integer NFP, Real tol = 0);

    /**
     * Returns the interpolation of the surface to the polar grids of the last Setup(): PolarInterp::Lagrange or
     * PolarInterp::Fourier.
     */
    PolarInterp Interp() const { return interp_; }

    /**
     * Returns the upsampling factor of the grid for the Lagrange interpolation of the surface of the last Setup(),
     * along the toroidal (dir = 0) or the poloidal (dir = 1) direction: 1 for PolarInterp::Fourier.
     */
    sctl::Integer InterpUpsample(const sctl::Integer dir) const { return (dir ? interp_up_ : interp_ut_); }

    /**
     * Add the corrections for the density F on the Nt x Np grid to the potential U at the targets, in SoA order.
     * Several densities can be stacked in F; their potentials are stacked in U. If U does not have the right size, it
     * is resized and set to zero first.
     */
    void operator()(sctl::Vector<Real>& U, const sctl::Vector<Real>& F) const;

  private:

    // The coordinates relative to the target and the derivatives at the coarse nodes of the local targets trg0 to
    // trg1 - 1 (see detail_singcorr::FourierShift::Eval()), to V, by the Lagrange interpolation from up of the order
    // IORD (as for SetupTarget()); the coarse nodes in the order up.order and the targets of each together, whose
    // windows on the upsampled grid overlap.
    template <sctl::Integer IORD> void UpsampledCoarse(sctl::Iterator<Real> V, const Upsampled& up, sctl::Long trg0, sctl::Long trg1, const sctl::Vector<Real>& SrcCoord) const;

    // The corrections of local target i, for the interpolation order IORD (0 for the order of the tables below
    // MAX_INTERP_ORDER). Pc: the coordinates relative to the target and the derivatives at its coarse nodes (see
    // detail_singcorr::FourierShift::Eval()), or empty for the Lagrange interpolation from its patch; density_area as
    // SingularQuadParams::interp_density_area.
    template <sctl::Integer IORD> void SetupTarget(sctl::Long i, const sctl::Vector<Real>& SrcCoord, const sctl::Vector<Real>& SrcGrad, const sctl::Vector<Real>& Pc, const KernelFunction<Real,COORD_DIM,KDIM0,KDIM1>& ker, Real normal_orient, bool density_area, sctl::Vector<Real>& work_buffer);

    static void SetPatch(sctl::Vector<Real>& out, sctl::Long t0, sctl::Long p0, const sctl::Vector<Real>& in, sctl::Long Nt, sctl::Long Np, sctl::Integer PATCH_DIM);

    sctl::Comm comm_;
    std::shared_ptr<const Precomp> tables_; // the tables of the quadrature of the setup
    sctl::Long Nt_, Np_, Ntrg_, trg_dsp_; // the grid, and the targets of all the processes, of which the local ones are trg_dsp_ onwards
    sctl::Vector<sctl::Long> trg_t_, trg_p_; // the grid point of each local target
    sctl::Vector<Real> MGrid_; // the corrections of each local target (see Precomp)
    PolarInterp interp_; // the interpolation of the surface to the polar grids of the setup
    sctl::Integer interp_ut_, interp_up_; // the upsampling factors of its Lagrange interpolation
};

template <class Real, sctl::Integer KDIM0, sctl::Integer KDIM1, sctl::Integer HedgehogOrder> SingularCorrection<Real,KDIM0,KDIM1,HedgehogOrder>::Precomp::Precomp(const SingularQuadParams& params_) : params(params_) {
  SCTL_ASSERT(params.patch_rad > 0 && params.rad_nodes > 0 && params.ang_nodes > 0);
  PATCH_RAD = params.patch_rad;
  PATCH_DIM = 2 * PATCH_RAD + 1;
  INTERP_ORDER = InterpOrder(PATCH_RAD);
  RAD_DIM = params.rad_nodes;
  ANG_DIM = params.ang_nodes;
  ANGp = (ANG_DIM + VecLen - 1) / VecLen * VecLen; // the columns of U, padded to whole vectors
  Ngrid = PATCH_DIM * PATCH_DIM;
  Npolar = RAD_DIM * ANG_DIM;
  Kp = (KDIM0 * Ngrid + VecLen - 1) / VecLen * VecLen;
  WorkBuffSize = (Ngrid+VecLen+Npolar)*(COORD_DIM*4+1) + KDIM0*Npolar*KDIM1*HedgehogOrder_ + KDIM0*Ngrid*KDIM1;

  { // Set qx, qw
    sctl::Integer order = RAD_DIM;
    sctl::Vector<Real> qx_(order);
    sctl::Vector<Real> qw_(order);
    if (1) { // Set qx_, qw_
      sctl::ChebBasis<Real>::quad_rule(order, qx_, qw_);

      if (HedgehogOrder > 1) {
        for (long i = 0; i < qx_.Dim(); i++) {
          qw_[i] *= (Real)2 * qx_[i];
          qx_[i] = qx_[i] * qx_[i];
        }
      }
    } else { // Trapezoidal rule (does not work for Helmholtz imaginary part)
      for (sctl::Long i = 0; i < order; i++) {
        qx_[i] = (2 * i + 1) / (Real)(2 * order);
        qw_[i] = 1 / (Real)order;
      }
    }
    qx.Swap(qx_);
    qw.Swap(qw_);
  }
  { // Set Gpou, Ppou
    auto pou = [this](Real r) {
      Real a = 0;
      Real b = 1;
      //return r < a ? 1 : (r >= b ? 0 : sctl::exp<Real>(1 - 1 / (1 - ((r-a)/(b-a)) * ((r-a)/(b-a)))) );
      //return r >= b ? 0 : (r < a ? 1 : sctl::exp<Real>(2*sctl::exp<Real>(-(b-a)/(r-a)) / ((r-a)/(b-a)-1))); // BRUNO AND KUNYANSKY
      if (PATCH_DIM > 45) {
        return r < a ? 1 : sctl::exp<Real>(-(Real)36 * sctl::pow<10,Real>((r-a)/(b-a)));
      } else if (PATCH_DIM > 20) {
        return r < a ? 1 : sctl::exp<Real>(-(Real)36 * sctl::pow< 8,Real>((r-a)/(b-a)));
      } else {
        return r < a ? 1 : sctl::exp<Real>(-(Real)36 * sctl::pow< 6,Real>((r-a)/(b-a)));
      }
    };

    sctl::Vector<Real> Gpou(Ngrid);
    Real h = 1 / (Real)PATCH_RAD;
    sctl::omp_par::parallel_for(PATCH_DIM, [this,h,&Gpou,&pou](const sctl::Long i) {
      for (sctl::Integer j = 0; j < PATCH_DIM; j++){
        Real dr[2] = {(i - PATCH_RAD) * h, (j - PATCH_RAD) * h};
        Real r = sctl::sqrt<Real>(dr[0] * dr[0] + dr[1] * dr[1]);
        Gpou[i * PATCH_DIM + j] = -pou(r);
      }
    });

    sctl::Vector<Real> Ppou(Npolar);
    Real dt = 2 * sctl::const_pi<Real>() / ANG_DIM;
    sctl::omp_par::parallel_for(RAD_DIM, [this,dt,&Ppou,&pou](const sctl::Long i) {
      for (sctl::Integer j = 0; j < ANG_DIM; j++){
        Real dr = qw[i] * PATCH_RAD;
        Real rdt = qx[i] * PATCH_RAD * dt;
        Ppou[i * ANG_DIM + j] = pou(qx[i]) * dr * rdt;
      }
    });
    Gpou_.Swap(Gpou);
    Ppou_.Swap(Ppou);
    if (0) {
      // this does not give accurate error estimate for trapezoidal rule
      // since |r| is not smooth.
      Real sum0=0, sum1=0;
      for (auto a : Ppou_) sum0 += a;
      for (auto a : Gpou_) sum1 += a;
      std::cout<<"POU error: "<<(double)fabs((sum0+sum1)/(fabs(sum0)+fabs(sum1)))<<'\n';
    }
  }
  // The circle of coarse node n, from Mc_dsp (set below)
  const auto circle = [this](const sctl::Long n) { return (sctl::Integer)(std::upper_bound(Mc_dsp.begin(), Mc_dsp.end(), n) - Mc_dsp.begin()) - 1; };
  { // Set Mc, Mc_dsp, Npc, U, U_dsp: on a circle of radius rho grid spacings, data that the grid resolves has angular
    // frequencies to about pi * rho
    Mc.ReInit(RAD_DIM);
    Mc_dsp.ReInit(RAD_DIM);
    U_dsp.ReInit(RAD_DIM);
    sctl::ScratchBuf<sctl::Long> U_cnt(RAD_DIM); // the values of U of each circle
    for (sctl::Integer i = 0; i < RAD_DIM; i++) {
      const sctl::Integer m = (sctl::Integer)sctl::ceil<Real>(sctl::const_pi<Real>() * qx[i] * PATCH_RAD) + ANG_EXTRA;
      Mc[i] = (2 * m + 2 < ANG_DIM ? 2 * m + 2 : ANG_DIM);
      U_cnt[i] = (Mc[i] < ANG_DIM ? ANGp * Mc[i] : 0);
    }
    sctl::omp_par::scan(Mc.begin(), Mc_dsp.begin(), RAD_DIM, (sctl::Long)0);
    sctl::omp_par::scan(U_cnt.begin(), U_dsp.begin(), RAD_DIM, (sctl::Long)0);
    Npc = Mc_dsp[RAD_DIM - 1] + Mc[RAD_DIM - 1];
    const sctl::Long U_len = U_dsp[RAD_DIM - 1] + U_cnt[RAD_DIM - 1];
    U.ReInit(U_len);
    U.SetZero();
    // U[l][j] = D(2 pi l / ANG_DIM - 2 pi j / M), with D(x) = sin(M x / 2) / (M tan(x / 2)) the interpolant of the M
    // (even) angles; by columns, ANGp apart, one coarse node j of circle i a column, in parallel
    sctl::omp_par::parallel_for(Npc, [this,&circle](const sctl::Long n) {
      const sctl::Integer i = circle(n), M = Mc[i];
      if (M == ANG_DIM) return;
      const sctl::Long j = n - Mc_dsp[i];
      for (sctl::Integer l = 0; l < ANG_DIM; l++) {
        const Real x = 2 * sctl::const_pi<Real>() * (l / (Real)ANG_DIM - j / (Real)M);
        const Real s = sctl::sin<Real>(x / 2);
        U[U_dsp[i] + j * ANGp + l] = (sctl::fabs<Real>(s) < 1e-3 * sctl::machine_eps<Real>() ? (Real)1 : sctl::sin<Real>(M * x / 2) * sctl::cos<Real>(x / 2) / (M * s));
      }
    });
  }
  { // Set I_G2P, W_G2P
    sctl::Vector<sctl::Long> I_G2P_(Npc);
    sctl::Vector<Real> W_G2P_(Npc * 2 * INTERP_ORDER);

    Real h = 1 / (Real)(INTERP_ORDER - 1);
    auto lagrange_interp = [this,h](Real x, sctl::Integer i) { // the weight of node i at x \in [0,1]
      Real p=1;
      Real z = i * h;
      for (sctl::Integer j = 0; j < INTERP_ORDER; j++) {
        if (j != i) {
          Real y = j * h;
          p *= (x - y) / (z - y);
        }
      }
      return p;
    };
    sctl::omp_par::parallel_for(Npc, [this,&circle,h,&I_G2P_,&W_G2P_,&lagrange_interp](const sctl::Long j0) { // coarse node i1 of circle i0
      const sctl::Integer i0 = circle(j0);
      const sctl::Long i1 = j0 - Mc_dsp[i0];
      const Real h_ang = 2 * sctl::const_pi<Real>() / Mc[i0];
      Real x0 = (Real)0.5 + (Real)0.5 * qx[i0] * sctl::cos<Real>(h_ang * i1);
      Real x1 = (Real)0.5 + (Real)0.5 * qx[i0] * sctl::sin<Real>(h_ang * i1);

      sctl::Integer y0 = std::max<sctl::Integer>(0, std::min<sctl::Integer>((sctl::Integer)(x0 * (PATCH_DIM - 1) - (INTERP_ORDER - 1) / 2), PATCH_DIM - INTERP_ORDER));
      sctl::Integer y1 = std::max<sctl::Integer>(0, std::min<sctl::Integer>((sctl::Integer)(x1 * (PATCH_DIM - 1) - (INTERP_ORDER - 1) / 2), PATCH_DIM - INTERP_ORDER));

      Real z0 = (x0 * (PATCH_DIM - 1) - y0) * h;
      Real z1 = (x1 * (PATCH_DIM - 1) - y1) * h;

      I_G2P_[j0] = y0 * PATCH_DIM + y1;
      for (sctl::Integer j = 0; j < INTERP_ORDER; j++) {
        W_G2P_[(j0 * 2 + 0) * INTERP_ORDER + j] = lagrange_interp(z0, j);
        W_G2P_[(j0 * 2 + 1) * INTERP_ORDER + j] = lagrange_interp(z1, j);
      }
    });
    I_G2P.Swap(I_G2P_);
    W_G2P.Swap(W_G2P_);
  }
  { // Set HedgehogWts_
    sctl::Vector<Real> HedgehogWts(HedgehogOrder_);
    if (HedgehogOrder_ > 1) {
      constexpr Real interp_nds[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
      for (sctl::Integer k = 0; k < HedgehogOrder_; k++) {
        Real Pn = 1, Pd = 1;
        for (sctl::Integer i = 0; i < HedgehogOrder_; i++) {
          if (i != k) {
            Pn *= (interp_nds[i]);
            Pd *= (interp_nds[i]-interp_nds[k]);
          }
        }
        HedgehogWts[k] = Pn/Pd;
      }
    } else {
      HedgehogWts[0] = (Real)1;
    }
    HedgehogWts_.Swap(HedgehogWts);
  }
}

template <class Real, sctl::Integer KDIM0, sctl::Integer KDIM1, sctl::Integer HedgehogOrder> SingularCorrection<Real,KDIM0,KDIM1,HedgehogOrder>::SingularCorrection(const sctl::Comm& comm) : comm_(comm), Nt_(0), Np_(0), Ntrg_(0), trg_dsp_(0), interp_(PolarInterp::Lagrange), interp_ut_(1), interp_up_(1) {}

template <class Real, sctl::Integer KDIM0, sctl::Integer KDIM1, sctl::Integer HedgehogOrder> SingularQuadParams SingularCorrection<Real,KDIM0,KDIM1,HedgehogOrder>::QuadParams(const Real tol, const Real cond) {
  Real digits = std::max<Real>(1, -sctl::log<Real>(tol) / sctl::log<Real>(10));
  if (sctl::fabs<Real>(digits - sctl::round<Real>(digits)) < (Real)1e-6) digits = sctl::round<Real>(digits);
  // Fit to the error of Green's identity for the Laplace kernels on tori and rotating ellipses of anisotropy 1.3 to 4.4
  // (see the Singular quadrature section of the documentation): the patch radius grows with the anisotropy, for the
  // trapezoidal rule outside the patch; the radial nodes need only the digits; and the angles are those of the kernel,
  // whose angular profile on a grid of anisotropy c is analytic in a strip of half-width ln((c+1)/(c-1)) / 2, an even
  // number of them so that the rule is symmetric under the rotation by pi (for principal values). The hedgehog, fit
  // to the Hessian of the single layer in the test of virtual-casing, needs a larger patch and more angles, and its
  // radial nodes (3 times more, squared) set the distance of its points from the surface.
  const Real c = std::max<Real>(cond, (Real)1.2);
  SingularQuadParams params;
  params.patch_rad = (sctl::Integer)sctl::ceil<Real>(digits * ((Real)1.1 + (Real)0.5 * c));
  params.rad_nodes = (sctl::Integer)sctl::ceil<Real>((Real)2.6 * digits) + 2;
  params.ang_nodes = 2 * ((sctl::Integer)sctl::ceil<Real>(digits / sctl::log<Real>((c + 1) / (c - 1)) * sctl::log<Real>(10)) + 4);
  if (HedgehogOrder > 1) {
    params.patch_rad = (sctl::Integer)sctl::ceil<Real>((Real)1.3 * params.patch_rad);
    params.rad_nodes = 3 * (sctl::Integer)sctl::ceil<Real>((Real)1.6 * params.patch_rad);
    params.ang_nodes = 2 * (sctl::Integer)sctl::ceil<Real>((Real)0.7 * params.ang_nodes);
  }
  return params;
}

template <class Real, sctl::Integer KDIM0, sctl::Integer KDIM1, sctl::Integer HedgehogOrder> Real SingularCorrection<Real,KDIM0,KDIM1,HedgehogOrder>::GridAnisotropy(const sctl::Vector<Real>& dX, const sctl::Long Nt, const sctl::Long Np, const Real gNt_, const Real gNp_) {
  const sctl::Long N = Nt * Np;
  const Real gNt = (gNt_ > 0 ? gNt_ : (Real)Nt), gNp = (gNp_ > 0 ? gNp_ : (Real)Np);
  SCTL_ASSERT(dX.Dim() == COORD_DIM * 2 * N);
  return sctl::omp_par::parallel_reduce(N, (Real)1, [&dX,N,gNt,gNp](const sctl::Long i) { // the metric per grid spacing, [a c; c b], and the square root of the ratio of its eigenvalues (at least 1)
    Real a = 0, b = 0, c = 0;
    for (sctl::Integer k = 0; k < COORD_DIM; k++) {
      const Real xt = dX[(k * 2 + 0) * N + i] / gNt, xp = dX[(k * 2 + 1) * N + i] / gNp;
      a += xt * xt;
      b += xp * xp;
      c += xt * xp;
    }
    const Real m = (a + b) / 2, d = sctl::sqrt<Real>((a - b) * (a - b) / 4 + c * c);
    return sctl::sqrt<Real>((m + d) / (m - d));
  }, [](const Real x, const Real y) { return std::max<Real>(x, y); });
}

template <class Real, sctl::Integer KDIM0, sctl::Integer KDIM1, sctl::Integer HedgehogOrder> void SingularCorrection<Real,KDIM0,KDIM1,HedgehogOrder>::QuadGrid(sctl::Long& qNt, sctl::Long& qNp, const sctl::Vector<Real>& dX, const sctl::Long Nt, const sctl::Long Np, const Real tol, const SingularQuadParams& quad, const sctl::Long dNt, const sctl::Long dNp, const sctl::Long mt, const sctl::Long mp) {
  SCTL_ASSERT_MSG(!quad.upsample_t == !quad.upsample_p, "SingularQuadParams: the upsampling factors must be given together or not at all.");
  if (quad.upsample_t) {
    qNt = quad.upsample_t * mt;
    qNp = quad.upsample_p * mp;
    return;
  }

  // The least anisotropy of a grid of the surface, which depends only on the ratio of its dimensions: by golden-section
  // search on the logarithm of that ratio, about that of Nt x Np; the anisotropy at each point is a quasiconvex
  // function of it, and so is their maximum
  Real c_min;
  {
    const auto cond = [&dX, Nt, Np](const Real x) { return GridAnisotropy(dX, Nt, Np, Nt * sctl::exp<Real>(x), (Real)Np); };
    const Real g = (sctl::sqrt<Real>(5) - 1) / 2;
    Real a = -sctl::log<Real>(1024), b = sctl::log<Real>(1024);
    Real x0 = b - g * (b - a), x1 = a + g * (b - a);
    Real c0 = cond(x0), c1 = cond(x1);
    for (sctl::Integer i = 0; i < 40; i++) {
      if (c0 < c1) {
        b = x1;
        x1 = x0;
        c1 = c0;
        x0 = b - g * (b - a);
        c0 = cond(x0);
      } else {
        a = x0;
        x0 = x1;
        c0 = c1;
        x1 = a + g * (b - a);
        c1 = cond(x1);
      }
    }
    c_min = std::min<Real>(c0, c1);
  }
  if (c_min > 4) {
    SCTL_WARN("The surface mesh is highly anisotropic! Quadrature generation will be very slow. Consider using a better surface discretization.");
    std::cout<<"Mesh anisotropy = "<<c_min<<'\n';
  }

  // The grids of Ut mt x Up mp points, from the least Ut and Up for at least twice dNt x dNp, in order of their number
  // of points; a grid narrower than the patch at the least anisotropy is skipped without computing its anisotropy, as
  // the patch is nondecreasing in the anisotropy
  const Real c_max = std::max<Real>(6, (Real)1.1 * c_min);
  const auto patch_rad = [&quad, tol](const Real c) { return (quad.patch_rad ? quad.patch_rad : QuadParams(tol, c).patch_rad); };
  const sctl::Long R_min = patch_rad(1);
  const sctl::Long Ut0 = (2 * dNt + mt - 1) / mt, Up0 = (2 * dNp + mp - 1) / mp;
  for (sctl::Long P = Ut0 * Up0; ; P++) {
    bool found = false;
    Real c_best = 0;
    for (sctl::Long Ut = Ut0; Ut * Up0 <= P; Ut++) {
      if (P % Ut) continue;
      const sctl::Long gNt = Ut * mt, gNp = (P / Ut) * mp;
      if (2 * R_min + 1 > std::min(gNt, gNp)) continue;
      const Real c = GridAnisotropy(dX, Nt, Np, (Real)gNt, (Real)gNp);
      if (c > c_max || 2 * patch_rad(c) + 1 > std::min(gNt, gNp) || (found && c >= c_best)) continue;
      found = true;
      c_best = c;
      qNt = gNt;
      qNp = gNp;
    }
    if (found) return;
  }
}

template <class Real, sctl::Integer KDIM0, sctl::Integer KDIM1, sctl::Integer HedgehogOrder> void SingularCorrection<Real,KDIM0,KDIM1,HedgehogOrder>::Setup(const SingularQuadParams& params, sctl::Long skip_t, sctl::Long skip_p, sctl::Long Nt, sctl::Long Np, const sctl::Vector<Real>& Xsrc, const sctl::Vector<Real>& dXsrc, const KernelFunction<Real,COORD_DIM,KDIM0,KDIM1>& ker, Real normal_orient, const sctl::Vector<sctl::Long>& trg_idx, const sctl::Integer NFP, const Real tol) {
  if (!tables_ || tables_->params.patch_rad != params.patch_rad || tables_->params.rad_nodes != params.rad_nodes || tables_->params.ang_nodes != params.ang_nodes) {
    tables_ = nullptr; // the old tables freed before the new ones are built
    tables_ = std::make_shared<const Precomp>(params);
  }
  const Precomp& T = *tables_;
  SCTL_ASSERT(Nt >= T.PATCH_DIM && Np >= T.PATCH_DIM);
  assert(KDIM0 == ker.Dim(0));
  assert(KDIM1 == ker.Dim(1));

  // The targets of this process: trg_dsp_ onwards of the Ntrg_
  Nt_ = Nt;
  Np_ = Np;
  Ntrg_ = trg_idx.Dim();
  const sctl::Long np = comm_.Size(), rank = comm_.Rank();
  const sctl::Long a = rank * Ntrg_ / np, b = (rank + 1) * Ntrg_ / np, Nloc = b - a;
  trg_dsp_ = a;
  trg_t_.ReInit(Nloc);
  trg_p_.ReInit(Nloc);
  const sctl::Long Np0 = Np / skip_p;
  for (sctl::Long i = 0; i < Nloc; i++) {
    trg_t_[i] = (trg_idx[a + i] / Np0) * skip_t;
    trg_p_[i] = (trg_idx[a + i] % Np0) * skip_p;
  }
  MGrid_.ReInit(Nloc * KDIM1 * T.Kp);

  // The targets, if they are every st-th row and sp-th column of the first Mt rows of the target grid (else Mt = 0)
  sctl::Long st = 1, sp = 1, Mt = 0;
  if (Ntrg_) { // Set st, sp, Mt
    const sctl::Long Ntg = Nt / skip_t, Npg = Np / skip_p;
    sp = (Ntrg_ > 1 ? trg_idx[1] - trg_idx[0] : 1);
    if (sp > 0 && Npg % sp == 0 && Ntrg_ % (Npg / sp) == 0) {
      const sctl::Long Npt = Npg / sp, Mt0 = Ntrg_ / Npt;
      st = (Mt0 > 1 ? trg_idx[Npt] / Npg : 1);
      bool grid = (st > 0 && Ntg % (st * Mt0) == 0);
      for (sctl::Long i = 0; i < Ntrg_ && grid; i++) grid = (trg_idx[i] == (i / Npt) * st * Npg + (i % Npt) * sp);
      if (grid) Mt = Mt0;
    }
  }

  // The upsampling factors of the grid for the Lagrange interpolation of the surface: those of params, or the least, to
  // MAX_INTERP_UPSAMPLE along each direction, at which its error along the grid lines (see
  // detail_offsurf::LocalUpsampleLines()) is within tol/2, that of X relative to the grid spacing (the smaller of the
  // largest spacings along the two directions) and those of its derivatives relative to their largest size; 0 along a
  // direction where none is, and 1 without tol
  sctl::Integer Ut = 1, Up = 1;
  if (params.interp_upsample) {
    Ut = params.interp_upsample;
    Up = params.interp_upsample;
  } else if (tol > 0 && params.interp != PolarInterp::Fourier) {
    const sctl::Long N = Nt * Np;
    const auto max_size = [&dXsrc,N](const sctl::Integer d) { // of the derivatives along direction d
      return sctl::omp_par::parallel_reduce(N, (Real)0, [&dXsrc,N,d](const sctl::Long i) {
        Real s = 0;
        for (sctl::Integer k = 0; k < COORD_DIM; k++) s += dXsrc[(k * 2 + d) * N + i] * dXsrc[(k * 2 + d) * N + i];
        return sctl::sqrt<Real>(s);
      }, [](const Real x, const Real y) { return std::max<Real>(x, y); });
    };
    const Real s_t = max_size(0), s_p = max_size(1), h = std::min<Real>(s_t / Nt, s_p / Np);
    sctl::ScratchBuf<Real> dY_buf(COORD_DIM * N); // the derivatives along one direction
    const sctl::Vector<Real> dY(COORD_DIM * N, dY_buf.begin(), false);
    const auto upsample = [&Xsrc,&dXsrc,&dY_buf,&dY,&T,Nt,Np,N,s_t,s_p,h,tol](const sctl::Integer dir) {
      sctl::Long U = detail_offsurf::LocalUpsampleLines<Real>(Xsrc, Nt, Np, dir, 1 / h, tol / 2, T.INTERP_ORDER, 1);
      for (sctl::Integer d = 0; d < 2 && U > 0 && U <= MAX_INTERP_UPSAMPLE; d++) {
        for (sctl::Integer k = 0; k < COORD_DIM; k++) sctl::omp_par::memcpy(dY_buf.begin() + k * N, dXsrc.begin() + (k * 2 + d) * N, N);
        U = detail_offsurf::LocalUpsampleLines<Real>(dY, Nt, Np, dir, 1 / (d ? s_p : s_t), tol / 2, T.INTERP_ORDER, U);
      }
      return (U > 0 && U <= MAX_INTERP_UPSAMPLE ? (sctl::Integer)U : 0);
    };
    Ut = upsample(0);
    Up = upsample(1);
  }
  const bool lagrange_tol = (Ut && Up); // whether the Lagrange interpolation is within tol
  if (!lagrange_tol) {
    Ut = (Ut ? Ut : MAX_INTERP_UPSAMPLE);
    Up = (Up ? Up : MAX_INTERP_UPSAMPLE);
  }

  // The smallest cyclic interval of rows t0 to t0 + nt - 1 (modulo Nt) that holds those of the local targets, and the
  // largest nt of the processes
  sctl::Long t0 = 0, nt = 0, nt_max = 0;
  if (Nloc) {
    sctl::ScratchBuf<sctl::Long> rows(Nloc);
    std::copy(trg_t_.begin(), trg_t_.end(), rows.begin());
    std::sort(rows.begin(), rows.end());
    const sctl::Long n = std::unique(rows.begin(), rows.end()) - rows.begin();
    sctl::Long gap = rows[0] + Nt - rows[n - 1]; // the largest from a row to the next, cyclically
    t0 = rows[0];
    for (sctl::Long i = 1; i < n; i++) {
      if (rows[i] - rows[i - 1] > gap) {
        gap = rows[i] - rows[i - 1];
        t0 = rows[i];
      }
    }
    nt = Nt - gap + 1;
  }
  comm_.Allreduce(sctl::Ptr2ConstItr<sctl::Long>(&nt, 1), sctl::Ptr2Itr<sctl::Long>(&nt_max, 1), 1, sctl::CommOp::MAX);

  // Fourier interpolation of the surface to the polar grids, for all the targets at once, if params.interp gives it,
  // or if its estimated time is less than that of the Lagrange interpolation at each target of the process with the
  // most, when that is within tol: in ns on one core, from measurements on two AMD EPYC 9474F with all their 96 cores,
  // - the Lagrange interpolation of the 9 fields at 39 Gflop/s from the patch, and at 16 Gflop/s from the grid
  //   upsampled Ut x Up times, which the cores read from their shared caches; and the upsampling (see
  //   detail_singcorr::UpsampleRows()): real FFTs of the 9 Nt rows of length Np, for each row offset a complex FFT and
  //   its inverse of each of the 12 Np / 2 + 1 columns of length Nt, and real inverse FFTs of length Np of the 9 Ut Up
  //   Nr rows, those of the process, at 3.5 Gflop/s, and 3.5 ns for each value written;
  // - the Fourier interpolation: the setup of the Fourier coefficients (2 complex FFTs of the Nt x Np grid at 12
  //   Gflop/s and 10 ns for each point), and for each coarse node, 5 complex inverse FFTs of M points, at 12 Gflop/s
  //   if their 160 M bytes of input and output fit in 4 MB (about the cache of a core) and at 5 Gflop/s if not, 6 ns
  //   for each of the Nc Fourier coefficients and 4 ns for each value at a target. Every process computes the FFTs of
  //   all the targets. The FFTs have at least Ntrg_ points, which bounds that time from below before the setup of the
  //   FFTs.
  const double Nloc_max = (double)((Ntrg_ + np - 1) / np), P = (double)T.INTERP_ORDER;
  const double t_lagrange = [&T,Nloc_max,P,Nt,Np,nt_max,Ut,Up,lagrange_tol]() {
    if (!lagrange_tol) return std::numeric_limits<double>::infinity();
    const double flops_interp = Nloc_max * T.Npc * 9 * 2 * (P * P + P);
    if (Ut * Up == 1) return flops_interp / 39;
    const double Q = (double)(Np / 2 + 1), Nr = (double)(nt_max + 2 * T.PATCH_RAD) + P / Ut + 2, ld = Up * Np + 2 * Up * T.PATCH_RAD + P;
    const double flops = 9 * 2.5 * Nt * Np * std::log2(Np) + Ut * 12 * Q * 10 * Nt * std::log2(Nt) + 9 * Ut * Up * Nr * 2.5 * Np * std::log2(Np);
    return flops_interp / 16 + flops / 3.5 + 3.5 * (9 * 2 * Q * Nt + Ut * 12 * 2 * Q * Nr + 12 * Ut * Nr * ld);
  }();
  const double Ng = (double)(Nt * Np), t_coeff = Ng * (2 * 5 * std::log2(Ng) / 12 + 10);
  const auto t_fourier = [&T,Nloc_max,t_coeff](const double M, const double Nc) {
    const double rate = (160 * M <= 4e6 ? 12 : 5); // Gflop/s of the FFTs
    return t_coeff + T.Npc * (5 * 5 * M * std::log2(M) / rate + 6 * Nc + 4 * 9 * Nloc_max);
  };
  std::optional<detail_singcorr::FourierShift<Real>> fourier;
  if (Mt && (params.interp == PolarInterp::Fourier || (params.interp == PolarInterp::Auto && t_fourier((double)Ntrg_, 0) < t_lagrange))) {
    const sctl::Long NFPt = (Nt / skip_t) / (st * Mt); // the field periods of the target grid that the targets are on
    fourier.emplace(Xsrc, Nt, Np, skip_t * st, skip_p * sp, Mt, (NFP > 0 && NFPt % NFP == 0 ? NFP : 1));
  }
  const bool use_fourier = (fourier && fourier->Valid() && (params.interp == PolarInterp::Fourier || t_fourier((double)fourier->GridPoints(), (double)fourier->Coefficients()) < t_lagrange));
  if (params.interp == PolarInterp::Fourier && !use_fourier) SCTL_WARN("PolarInterp::Fourier is not possible for these targets or this surface; the Lagrange interpolation is used.");
  if (!use_fourier && !lagrange_tol) SCTL_WARN("The Lagrange interpolation of the surface to the polar grids may not reach the requested accuracy.");
  interp_ = (use_fourier ? PolarInterp::Fourier : PolarInterp::Lagrange);
  interp_ut_ = (use_fourier ? 1 : Ut);
  interp_up_ = (use_fourier ? 1 : Up);
  const bool upsample = (!use_fourier && Ut * Up > 1);

  sctl::ScratchBuf<Real> offset(use_fourier || upsample ? 2 * T.Npc : 0); // of each coarse node from its target, in rows and columns of the grid
  if (use_fourier || upsample) {
    for (sctl::Integer i = 0; i < T.RAD_DIM; i++) {
      const Real r = T.qx[i] * T.PATCH_RAD;
      for (sctl::Integer j = 0; j < T.Mc[i]; j++) {
        const Real ang = 2 * sctl::const_pi<Real>() * j / T.Mc[i];
        offset[2 * (T.Mc_dsp[i] + j) + 0] = r * sctl::cos<Real>(ang);
        offset[2 * (T.Mc_dsp[i] + j) + 1] = r * sctl::sin<Real>(ang);
      }
    }
  }

  // The coordinates and derivatives at the coarse nodes of each local target, by Fourier interpolation (see SetupTarget())
  sctl::ScratchBuf<Real> Pc_buf(use_fourier ? Nloc * 9 * T.Npc : 0);
  if (use_fourier) fourier->Eval(Pc_buf.begin(), offset.begin(), T.Npc, Xsrc, a, b);

  // The surface on the upsampled grid (see Upsampled), on the rows of the surface grid from those of the first of the
  // windows of the targets of row t0 to the last of those of row t0 + nt - 1: the first row and column of the window of
  // each coarse node, from the point of its target, the least and the largest row of the windows, dt0 and dt1, and the
  // most columns on either side
  const sctl::Integer Pw = T.INTERP_ORDER;
  const auto window = [&offset,Pw](const sctl::Long j, const sctl::Integer d, const sctl::Integer U) { return (sctl::Long)sctl::floor<Real>(U * offset[2 * j + d]) - Pw / 2 + 1; };
  const auto floor_div = [](const sctl::Long i, const sctl::Long n) { return (i - ((i % n) + n) % n) / n; };
  sctl::Long dt0 = 0, dt1 = 0, ext = 0;
  for (sctl::Long j = 0; j < (upsample ? T.Npc : 0); j++) {
    dt0 = std::min(dt0, window(j, 0, Ut));
    dt1 = std::max(dt1, window(j, 0, Ut) + Pw - 1);
    ext = std::max(ext, std::max(-window(j, 1, Up), window(j, 1, Up) + Pw - 1));
  }
  const sctl::Long c0 = floor_div(dt0, Ut), Nr = (upsample && Nloc ? nt + floor_div(dt1, Ut) - c0 : 0), ld_row = Up * Np + 2 * ext;
  sctl::ScratchBuf<sctl::Long> I_up(upsample ? T.Npc : 0), order_up(upsample ? T.Npc : 0);
  sctl::ScratchBuf<Real> W_up(upsample ? 2 * Pw * T.Npc : 0), Y_up(12 * Ut * Nr * ld_row);
  if (upsample) {
    for (sctl::Long j = 0; j < T.Npc; j++) {
      const sctl::Long i0 = window(j, 0, Ut), i1 = window(j, 1, Up);
      I_up[j] = i0 * ld_row + i1;
      detail_offsurf::LocalWeights<Real>(W_up.begin() + (2 * j + 0) * Pw, Pw, Ut * offset[2 * j + 0] - (i0 + Pw / 2 - 1));
      detail_offsurf::LocalWeights<Real>(W_up.begin() + (2 * j + 1) * Pw, Pw, Up * offset[2 * j + 1] - (i1 + Pw / 2 - 1));
    }
    std::iota(order_up.begin(), order_up.end(), 0);
    std::stable_sort(order_up.begin(), order_up.end(), [&I_up](const sctl::Long i, const sctl::Long j) { return I_up[i] < I_up[j]; });
    sctl::ScratchBuf<Real> scal(9); // the derivatives per grid spacing
    for (sctl::Integer k = 0; k < 9; k++) scal[k] = (k < COORD_DIM ? 1 : 1 / (Real)((k - COORD_DIM) % 2 ? Np : Nt));
    if (Nr) detail_singcorr::UpsampleRows<Real>(Y_up.begin(), t0 + c0, Nr, ext, [&Xsrc,&dXsrc,Nt,Np](const sctl::Long k) { return (k < COORD_DIM ? Xsrc.begin() + k * Nt * Np : dXsrc.begin() + (k - COORD_DIM) * Nt * Np); }, scal.begin(), 9, COORD_DIM, Nt, Np, Ut, Up);
  }
  const Upsampled up{Ut, Up, Nt, t0, -Ut * c0, ext, ld_row, Ut * Nr * ld_row, Y_up.begin(), I_up.begin(), order_up.begin(), W_up.begin()};

  const sctl::Integer Nthread = omp_get_max_threads();
  const bool density_area = params.interp_density_area;
  sctl::omp_par::parallel_for(Nthread, [this,Nloc,Nthread,&Xsrc,&dXsrc,&ker,normal_orient,&T,&Pc_buf,use_fourier,&up,upsample,density_area](const sctl::Long tid) {
    // The work buffer of the thread, in its scratch memory, which the next setup uses again (see SurfaceOp::SurfGrad)
    sctl::ScratchBuf<Real> work_buff_buf(T.WorkBuffSize);
    sctl::Vector<Real> work_buff(work_buff_buf, false);
    sctl::ScratchBuf<Real> Pc_up(upsample ? UPSAMPLE_TRG_BLOCK * 9 * T.Npc : 0); // of a block of targets, from up
    const sctl::Long i0 = Nloc * (tid + 0) / Nthread;
    const sctl::Long i1 = Nloc * (tid + 1) / Nthread;
    for (sctl::Long i = i0; i < i1; i++) {
      const sctl::Long ib = (i - i0) % UPSAMPLE_TRG_BLOCK; // in its block
      if (upsample && !ib) {
        if (T.INTERP_ORDER == MAX_INTERP_ORDER) UpsampledCoarse<MAX_INTERP_ORDER>(Pc_up.begin(), up, i, std::min<sctl::Long>(i + UPSAMPLE_TRG_BLOCK, i1), Xsrc);
        else UpsampledCoarse<0>(Pc_up.begin(), up, i, std::min<sctl::Long>(i + UPSAMPLE_TRG_BLOCK, i1), Xsrc);
      }
      const sctl::Iterator<Real> pc = (use_fourier ? Pc_buf.begin() + i * 9 * T.Npc : Pc_up.begin() + ib * 9 * T.Npc);
      const sctl::Vector<Real> Pc(use_fourier || upsample ? 9 * T.Npc : 0, pc, false);
      if (T.INTERP_ORDER == MAX_INTERP_ORDER) SetupTarget<MAX_INTERP_ORDER>(i, Xsrc, dXsrc, Pc, ker, normal_orient, density_area, work_buff);
      else SetupTarget<0>(i, Xsrc, dXsrc, Pc, ker, normal_orient, density_area, work_buff);
    }
  });
}

template <class Real, sctl::Integer KDIM0, sctl::Integer KDIM1, sctl::Integer HedgehogOrder> template <sctl::Integer IORD> void SingularCorrection<Real,KDIM0,KDIM1,HedgehogOrder>::UpsampledCoarse(const sctl::Iterator<Real> V, const Upsampled& up, const sctl::Long trg0, const sctl::Long trg1, const sctl::Vector<Real>& SrcCoord) const {
  const Precomp& T = *tables_;
  const sctl::Long Nt = Nt_, Np = Np_, Npc = T.Npc, ld = up.ld_field;
  const sctl::Integer INTERP_ORDER = (IORD ? IORD : T.INTERP_ORDER);
  constexpr sctl::Integer IVecLen = InterpVecLen(IORD);
  constexpr sctl::Integer NV_MAX = (IORD ? IORD : MAX_INTERP_ORDER) / IVecLen;
  using IVec = sctl::Vec<Real, IVecLen>;
  const sctl::Integer NV = INTERP_ORDER / IVecLen; // vectors in a row of a window
  // To coarse node j, the value of a component is a^T W b, for the INTERP_ORDER x INTERP_ORDER window W at I[j] and
  // the 1D weights a, b in up.W (as W_G2P of Precomp); for a coordinate, W is that of its value at the nearest point
  // of the surface grid less the target plus that of the difference (see Upsampled), so that no digits are lost. The
  // coordinates first, then the derivatives, COORD_DIM components at a time
  for (sctl::Integer c = 0; c < 3; c++) {
    const sctl::Long field0 = (c ? c : 3) * COORD_DIM * ld, dD = (c ? 0 : -3 * COORD_DIM * ld);
    for (sctl::Long n = 0; n < Npc; n++) {
      const sctl::Long j = up.order[n];
      const sctl::ConstIterator<Real> a = up.W + j * 2 * INTERP_ORDER, b = a + INTERP_ORDER;
      IVec bv[NV_MAX];
      for (sctl::Integer v = 0; v < NV_MAX; v++) bv[v] = (v < NV ? IVec::Load(&b[v * IVecLen]) : IVec::Zero());
      for (sctl::Long i = trg0; i < trg1; i++) {
        const sctl::Long t = trg_t_[i], p = trg_p_[i];
        const sctl::ConstIterator<Real> W = up.Point(t, p) + up.I[j] + field0;
        IVec x[COORD_DIM];
        for (sctl::Integer k = 0; k < COORD_DIM; k++) x[k] = (c ? IVec::Zero() : IVec::Load1(&SrcCoord[(k * Nt + t) * Np + p]));
        IVec Vk[COORD_DIM][NV_MAX];
        for (sctl::Integer k = 0; k < COORD_DIM; k++) {
          for (sctl::Integer v = 0; v < NV_MAX; v++) Vk[k][v] = IVec::Zero();
        }
        for (sctl::Integer i0 = 0; i0 < INTERP_ORDER; i0++) {
          const IVec ai = IVec::Load1(&a[i0]);
          for (sctl::Integer k = 0; k < COORD_DIM; k++) {
            for (sctl::Integer v = 0; v < NV; v++) {
              const sctl::Long l = k * ld + i0 * up.ld_row + v * IVecLen;
              const IVec w = IVec::Load(&W[l]) - x[k];
              Vk[k][v] = FMA(ai, (dD ? w + IVec::Load(&W[l + dD]) : w), Vk[k][v]);
            }
          }
        }
        for (sctl::Integer k = 0; k < COORD_DIM; k++) {
          IVec acc = Vk[k][0] * bv[0];
          for (sctl::Integer v = 1; v < NV; v++) acc = FMA(Vk[k][v], bv[v], acc);
          V[((i - trg0) * Npc + j) * 3 * COORD_DIM + c * COORD_DIM + k] = sctl::reduce(acc);
        }
      }
    }
  }
}

template <class Real, sctl::Integer KDIM0, sctl::Integer KDIM1, sctl::Integer HedgehogOrder> template <sctl::Integer IORD> void SingularCorrection<Real,KDIM0,KDIM1,HedgehogOrder>::SetupTarget(sctl::Long trg, const sctl::Vector<Real>& SrcCoord, const sctl::Vector<Real>& SrcGrad, const sctl::Vector<Real>& Pc, const KernelFunction<Real,COORD_DIM,KDIM0,KDIM1>& ker, Real normal_orient, const bool density_area, sctl::Vector<Real>& work_buff) {
  const sctl::Long Nt = Nt_, Np = Np_, t = trg_t_[trg], p = trg_p_[trg];

  const Precomp& tables = *tables_;
  const sctl::Integer PATCH_DIM = tables.PATCH_DIM;
  const sctl::Integer RAD_DIM = tables.RAD_DIM;
  const sctl::Integer ANG_DIM = tables.ANG_DIM;
  const sctl::Integer ANGp = tables.ANGp;
  const sctl::Long Ngrid = tables.Ngrid;
  const sctl::Long Npolar = tables.Npolar;
  const sctl::Vector<Real>& Gpou_ = tables.Gpou_;
  const sctl::Vector<Real>& Ppou_ = tables.Ppou_;
  const sctl::Vector<sctl::Long>& I_G2P = tables.I_G2P;
  const sctl::Vector<Real>& W_G2P = tables.W_G2P;
  const sctl::Vector<Real>& HedgehogWts_ = tables.HedgehogWts_;
  const sctl::Vector<sctl::Integer>& Mc = tables.Mc;
  const sctl::Vector<sctl::Long>& Mc_dsp = tables.Mc_dsp;
  const sctl::Vector<sctl::Long>& U_dsp = tables.U_dsp;
  const sctl::Vector<Real>& U = tables.U;
  const sctl::Long Npc = tables.Npc;
  const bool coarse = (Npc < Npolar); // whether there are fewer coarse nodes than polar ones

  // The order of the interpolation (a constant for IORD > 0) and its vectors (see InterpVecLen)
  const sctl::Integer INTERP_ORDER = (IORD ? IORD : tables.INTERP_ORDER);
  constexpr sctl::Integer IVecLen = InterpVecLen(IORD);
  constexpr sctl::Integer INTERP_ORDER_MAX = (IORD ? IORD : MAX_INTERP_ORDER); // for the sizes of arrays
  using IVec = sctl::Vec<Real, IVecLen>;

  Real invNt = 1 / (Real)Nt;
  Real invNp = 1 / (Real)Np;

  SCTL_ASSERT(work_buff.Dim() >= tables.WorkBuffSize);

  sctl::Vector<Real> G (    COORD_DIM * Ngrid, work_buff.begin() + (Ngrid+VecLen)*COORD_DIM*0, false);
  sctl::Vector<Real> Gg(2 * COORD_DIM * Ngrid, work_buff.begin() + (Ngrid+VecLen)*COORD_DIM*1, false);
  sctl::Vector<Real> Gn(    COORD_DIM * Ngrid, work_buff.begin() + (Ngrid+VecLen)*COORD_DIM*3, false);
  sctl::Vector<Real> Ga(                Ngrid, work_buff.begin() + (Ngrid+VecLen)*COORD_DIM*4, false);

  sctl::Vector<Real> P (    COORD_DIM * Npolar, work_buff.begin() + (Ngrid+VecLen)*(COORD_DIM*4+1) + Npolar*COORD_DIM*0, false);
  sctl::Vector<Real> Pg(2 * COORD_DIM * Npolar, work_buff.begin() + (Ngrid+VecLen)*(COORD_DIM*4+1) + Npolar*COORD_DIM*1, false);
  sctl::Vector<Real> Pn(    COORD_DIM * Npolar, work_buff.begin() + (Ngrid+VecLen)*(COORD_DIM*4+1) + Npolar*COORD_DIM*3, false);
  sctl::Vector<Real> Pa(                Npolar, work_buff.begin() + (Ngrid+VecLen)*(COORD_DIM*4+1) + Npolar*COORD_DIM*4, false);

  // The corrections of the target, KDIM0 * Ngrid rows of KDIM1, after the polar values (MPolar)
  sctl::Matrix<Real> MGrid(KDIM0 * Ngrid, KDIM1, work_buff.begin() + (Ngrid+VecLen+Npolar)*(COORD_DIM*4+1) + KDIM0*Npolar*KDIM1*HedgehogOrder_, false);

  sctl::StaticArray<Real, COORD_DIM> TrgCoord_;
  sctl::Vector<Real> TrgCoord(COORD_DIM, TrgCoord_, false);
  for (sctl::Integer k = 0; k < COORD_DIM; k++) { // Set TrgCoord
    TrgCoord[k] = SrcCoord[(k * Nt + t) * Np + p];
  }

  sctl::StaticArray<Real, COORD_DIM*HedgehogOrder_> TrgCoordPolar_;
  sctl::Vector<Real> TrgCoordPolar;
  if (HedgehogOrder_ > 1) {
    constexpr Real interp_nds[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};

    Real n[COORD_DIM];
    const sctl::Long N = Nt * Np;
    const sctl::Long offset = t * Np + p;
    n[0] = SrcGrad[2 * N + offset] * SrcGrad[5 * N + offset] - SrcGrad[3 * N + offset] * SrcGrad[4 * N + offset];
    n[1] = SrcGrad[4 * N + offset] * SrcGrad[1 * N + offset] - SrcGrad[5 * N + offset] * SrcGrad[0 * N + offset];
    n[2] = SrcGrad[0 * N + offset] * SrcGrad[3 * N + offset] - SrcGrad[1 * N + offset] * SrcGrad[2 * N + offset];
    Real r = sctl::sqrt<Real>(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);

    Real scal = sctl::sqrt<Real>(r * invNt * invNp) * normal_orient / r * (-20.0/RAD_DIM);
    for (sctl::Integer k = 0; k < COORD_DIM; k++) n[k] *= scal;

    TrgCoordPolar.ReInit(COORD_DIM*HedgehogOrder_, TrgCoordPolar_, false);
    for (sctl::Integer k = 0; k < COORD_DIM; k++) {
      for (sctl::Integer i = 0; i < HedgehogOrder_; i++) {
        TrgCoordPolar[k*HedgehogOrder_+i] = TrgCoord[k] + interp_nds[i]*n[k];
      }
    }
  } else {
    TrgCoordPolar.ReInit(COORD_DIM, TrgCoord.begin(), false);
  }

  SetPatch(G , t, p, SrcCoord     , Nt, Np, PATCH_DIM);
  SetPatch(Gg, t, p, SrcGrad      , Nt, Np, PATCH_DIM);
  for (sctl::Integer k = 0; k < COORD_DIM; k++) { // the coordinates relative to the target, so that the polar points near it lose no digits
    const Real x0 = TrgCoord[k];
    for (sctl::Long i = 0; i < Ngrid; i++) G[k * Ngrid + i] -= x0;
    if (HedgehogOrder_ > 1) {
      for (sctl::Integer i = 0; i < HedgehogOrder_; i++) TrgCoordPolar[k * HedgehogOrder_ + i] -= x0;
    }
    TrgCoord[k] = 0; // and TrgCoordPolar without the hedgehog, which is a view of it
  }

  for (sctl::Long i = 0; i < Ngrid; i++) {
    Real n0 = Gg[2 * Ngrid + i] * Gg[5 * Ngrid + i] - Gg[3 * Ngrid + i] * Gg[4 * Ngrid + i];
    Real n1 = Gg[4 * Ngrid + i] * Gg[1 * Ngrid + i] - Gg[5 * Ngrid + i] * Gg[0 * Ngrid + i];
    Real n2 = Gg[0 * Ngrid + i] * Gg[3 * Ngrid + i] - Gg[1 * Ngrid + i] * Gg[2 * Ngrid + i];
    Real r = sctl::sqrt<Real>(n0 * n0 + n1 * n1 + n2 * n2);
    Real inv_r = 1 / r;
    Gn[0 * Ngrid + i] = n0 * inv_r * normal_orient;
    Gn[1 * Ngrid + i] = n1 * inv_r * normal_orient;
    Gn[2 * Ngrid + i] = n2 * inv_r * normal_orient;
    Ga[i] = r * invNt * invNp;
    Gg[0 * Ngrid + i] *= invNt;
    Gg[2 * Ngrid + i] *= invNt;
    Gg[4 * Ngrid + i] *= invNt;
    Gg[1 * Ngrid + i] *= invNp;
    Gg[3 * Ngrid + i] *= invNp;
    Gg[5 * Ngrid + i] *= invNp;
  }

  { // The values at the coarse nodes (from Pc, or by Lagrange interpolation), then trigonometric interpolation to the
    // polar grid
    // To coarse node j, the value of a component is a^T W b, for the INTERP_ORDER x INTERP_ORDER window W of its patch
    // values at I_G2P[j] and the 1D weights a, b of W_G2P: the rows of W scaled by a and summed, in vectors, then the
    // dot with b. COORD_DIM components at a time, Ngrid apart in Vin and Npc apart in Vout.
    static constexpr sctl::Integer NV_MAX = INTERP_ORDER_MAX / IVecLen;
    const sctl::Integer NV = INTERP_ORDER / IVecLen; // vectors in a row of a window
    auto interp = [&I_G2P,Npc,&W_G2P,Ngrid,PATCH_DIM,INTERP_ORDER,NV](const sctl::Iterator<Real> Vout, const sctl::ConstIterator<Real> Vin) {
      SCTL_UNUSED(INTERP_ORDER);
      SCTL_UNUSED(NV);
      for (sctl::Long j = 0; j < Npc; j++) {
        const sctl::ConstIterator<Real> a = W_G2P.begin() + j * 2 * INTERP_ORDER, b = a + INTERP_ORDER;
        const sctl::ConstIterator<Real> W = Vin + I_G2P[j];
        IVec V[COORD_DIM][NV_MAX]; // all of them set, also those past NV for a run-time order, for -Wmaybe-uninitialized
        for (sctl::Integer k = 0; k < COORD_DIM; k++) {
          for (sctl::Integer v = 0; v < NV_MAX; v++) V[k][v] = IVec::Zero();
        }
        for (sctl::Integer i0 = 0; i0 < INTERP_ORDER; i0++) {
          const IVec ai = IVec::Load1(&a[i0]);
          for (sctl::Integer k = 0; k < COORD_DIM; k++) {
            for (sctl::Integer v = 0; v < NV; v++) V[k][v] = FMA(ai, IVec::Load(&W[k * Ngrid + i0 * PATCH_DIM + v * IVecLen]), V[k][v]);
          }
        }
        IVec bv[NV_MAX];
        for (sctl::Integer v = 0; v < NV_MAX; v++) bv[v] = (v < NV ? IVec::Load(&b[v * IVecLen]) : IVec::Zero());
        for (sctl::Integer k = 0; k < COORD_DIM; k++) {
          IVec acc = V[k][0] * bv[0];
          for (sctl::Integer v = 1; v < NV; v++) acc = FMA(V[k][v], bv[v], acc);
          Vout[k * Npc + j] = sctl::reduce(acc);
        }
      }
    };
    // The coordinates at the coarse nodes to Vp and the derivatives to Vg, Npc apart: those of Pc, or by Lagrange
    // interpolation
    const auto coarse_values = [&interp,&Pc,&G,&Gg,Ngrid,Npc](const sctl::Iterator<Real> Vp, const sctl::Iterator<Real> Vg) {
      if (Pc.Dim()) {
        for (sctl::Long j = 0; j < Npc; j++) {
          for (sctl::Integer k = 0; k < COORD_DIM; k++) Vp[k * Npc + j] = Pc[j * 3 * COORD_DIM + k];
          for (sctl::Integer k = 0; k < 2 * COORD_DIM; k++) Vg[k * Npc + j] = Pc[j * 3 * COORD_DIM + COORD_DIM + k];
        }
        return;
      }
      interp(Vp, G.begin());
      interp(Vg, Gg.begin());
      interp(Vg + COORD_DIM * Npc, Gg.begin() + COORD_DIM * Ngrid);
    };
    if (!coarse) {
      coarse_values(P.begin(), Pg.begin());
    } else {
      // The NC = 3*COORD_DIM components on the coarse nodes, then on the polar grid: on circle i, U of the circle times
      // its Mc[i] values (the same values when Mc[i] = ANG_DIM), VecLen rows of U at a time, its columns scaled by the
      // values and summed
      constexpr sctl::Integer NC = 3 * COORD_DIM;
      sctl::ScratchBuf<Real> Vc_buf(NC * Npc);
      coarse_values(Vc_buf.begin(), Vc_buf.begin() + COORD_DIM * Npc);
      const auto Vf = [&P,&Pg,Npolar](const sctl::Integer k) { return (k < COORD_DIM ? P.begin() + k * Npolar : Pg.begin() + (k - COORD_DIM) * Npolar); };
      for (sctl::Integer i = 0; i < RAD_DIM; i++) {
        const sctl::Integer M = Mc[i];
        const sctl::ConstIterator<Real> vc = Vc_buf.begin() + Mc_dsp[i];
        if (M == ANG_DIM) {
          for (sctl::Integer k = 0; k < NC; k++) {
            for (sctl::Integer l = 0; l < ANG_DIM; l++) Vf(k)[i * ANG_DIM + l] = vc[k * Npc + l];
          }
          continue;
        }
        const sctl::ConstIterator<Real> Ui = U.begin() + U_dsp[i];
        for (sctl::Integer l0 = 0; l0 < ANG_DIM; l0 += VecLen) {
          Vec acc[NC];
          for (sctl::Integer k = 0; k < NC; k++) acc[k] = Vec::Zero();
          for (sctl::Integer j = 0; j < M; j++) {
            const Vec u = Vec::LoadAligned(&Ui[j * ANGp + l0]);
            for (sctl::Integer k = 0; k < NC; k++) acc[k] = FMA(u, Vec::Load1(&vc[k * Npc + j]), acc[k]);
          }
          for (sctl::Integer k = 0; k < NC; k++) {
            const sctl::Iterator<Real> vf = Vf(k) + i * ANG_DIM + l0;
            if (l0 + VecLen <= ANG_DIM) {
              acc[k].Store(&vf[0]);
            } else {
              alignas(sizeof(Vec)) Real tmp[VecLen];
              acc[k].StoreAligned(tmp);
              for (sctl::Integer l = 0; l < ANG_DIM - l0; l++) vf[l] = tmp[l];
            }
          }
        }
      }
    }
    for (sctl::Long i = 0; i < Npolar; i++) { // Compute Pn, Pa
       Real n0 = Pg[2 * Npolar + i] * Pg[5 * Npolar + i] - Pg[3 * Npolar + i] * Pg[4 * Npolar + i];
       Real n1 = Pg[4 * Npolar + i] * Pg[1 * Npolar + i] - Pg[5 * Npolar + i] * Pg[0 * Npolar + i];
       Real n2 = Pg[0 * Npolar + i] * Pg[3 * Npolar + i] - Pg[1 * Npolar + i] * Pg[2 * Npolar + i];
       Real r = sctl::sqrt<Real>(n0 * n0 + n1 * n1 + n2 * n2);
       n0 /= r;
       n1 /= r;
       n2 /= r;
       Pn[0 * Npolar + i] = n0 * normal_orient;
       Pn[1 * Npolar + i] = n1 * normal_orient;
       Pn[2 * Npolar + i] = n2 * normal_orient;
       Pa[i] = r;
    }
  }

  { // Subtract singular part from U
    { // Subtract singular part from U
      ker.BuildMatrix(G, Gn, TrgCoord, MGrid);
      for (sctl::Integer k0 = 0; k0 < KDIM0; k0++) { // apply weights (Ga * Gpou, and Ga at the end for density_area)
        for (sctl::Integer k1 = 0; k1 < KDIM1; k1++) {
          for (sctl::Long i = 0; i < Ngrid; i++) {
            MGrid[k0 * Ngrid + i][k1] *= (density_area ? 1 : Ga[i]) * Gpou_[i];
          }
        }
      }
    }
    { // Add singular part to U
      sctl::Matrix<Real> MPolar(KDIM0 * Npolar, KDIM1 * HedgehogOrder_, work_buff.begin() + (Ngrid+VecLen+Npolar)*(COORD_DIM*4+1), false);

      ker.BuildMatrix(P, Pn, TrgCoordPolar, MPolar); // MPolar <-- ker(P, Pn, TrgCoordPolar)
      for (sctl::Integer k0 = 0; k0 < KDIM0; k0++) { // MPolar <-- Mpolar * Pa * Ppou (without Pa for density_area)
        for (sctl::Integer j = 0; j < KDIM1*HedgehogOrder_; j++) {
          for (sctl::Long i = 0; i < Npolar; i++) {
            MPolar[k0 * Npolar + i][j] *= (density_area ? 1 : Pa[i]) * Ppou_[i];
          }
        }
      }
      // The KDIM0*KDIM1 values of each polar point (its hedgehog values combined), Vf, and then those of the coarse
      // nodes, Vc: the transpose of the trigonometric interpolation, on circle i U^T times its ANG_DIM values
      // (Vf padded with zeros, which the vectors of the last circle read past its end)
      sctl::ScratchBuf<Real> V_buf(KDIM0 * KDIM1 * Npolar + (coarse ? VecLen + KDIM0 * KDIM1 * Npc : 0));
      const sctl::Iterator<Real> Vf = V_buf.begin(), Vc = (coarse ? Vf + KDIM0 * KDIM1 * Npolar + VecLen : Vf);
      if (coarse) {
        for (sctl::Integer l = 0; l < VecLen; l++) Vf[KDIM0 * KDIM1 * Npolar + l] = 0;
      }
      for (sctl::Integer k0 = 0; k0 < KDIM0; k0++) {
        for (sctl::Long j = 0; j < Npolar; j++) {
          const sctl::ConstIterator<Real> MPolar_ = MPolar[k0 * Npolar + j];
          for (sctl::Integer k1 = 0; k1 < KDIM1; k1++) {
            Real v = 0;
            for (sctl::Integer l = 0; l < HedgehogOrder_; l++) v += MPolar_[k1 * HedgehogOrder_ + l] * HedgehogWts_[l];
            Vf[(k0 * KDIM1 + k1) * Npolar + j] = v;
          }
        }
      }
      if (coarse) { // value j of circle i: the dot of column j of U with the ANG_DIM values of the circle, in vectors
        constexpr sctl::Integer NC = KDIM0 * KDIM1;
        for (sctl::Integer i = 0; i < RAD_DIM; i++) {
          const sctl::Integer M = Mc[i];
          const sctl::ConstIterator<Real> vf = Vf + i * ANG_DIM;
          const sctl::Iterator<Real> vc = Vc + Mc_dsp[i];
          if (M == ANG_DIM) {
            for (sctl::Integer k = 0; k < NC; k++) {
              for (sctl::Integer l = 0; l < ANG_DIM; l++) vc[k * Npc + l] = vf[k * Npolar + l];
            }
            continue;
          }
          const sctl::ConstIterator<Real> Ui = U.begin() + U_dsp[i];
          for (sctl::Integer j = 0; j < M; j++) {
            Vec acc[NC];
            for (sctl::Integer k = 0; k < NC; k++) acc[k] = Vec::Zero();
            for (sctl::Integer l0 = 0; l0 < ANG_DIM; l0 += VecLen) {
              const Vec u = Vec::LoadAligned(&Ui[j * ANGp + l0]);
              for (sctl::Integer k = 0; k < NC; k++) acc[k] = FMA(u, Vec::Load(&vf[k * Npolar + l0]), acc[k]);
            }
            for (sctl::Integer k = 0; k < NC; k++) vc[k * Npc + j] = sctl::reduce(acc[k]);
          }
        }
      }

      // MGrid <-- the transpose of the Lagrange interpolation times Vc: for a source component, with v the KDIM1 values
      // of coarse node j, the window of MGrid at I_G2P[j] gets a b^T v; row i0 of the window, its INTERP_ORDER * KDIM1
      // values contiguous, gets a[i0] times u = b (x) v.
      constexpr sctl::Integer NU_MAX = INTERP_ORDER_MAX * KDIM1 / IVecLen;
      const sctl::Integer NU = INTERP_ORDER * KDIM1 / IVecLen; // vectors in a row of a window
      for (sctl::Long j = 0; j < Npc; j++) {
        const sctl::ConstIterator<Real> a = W_G2P.begin() + j * 2 * INTERP_ORDER, b = a + INTERP_ORDER;
        for (sctl::Integer k0 = 0; k0 < KDIM0; k0++) {
          alignas(sizeof(IVec)) Real u[INTERP_ORDER_MAX * KDIM1];
          for (sctl::Integer k1 = 0; k1 < KDIM1; k1++) {
            const Real v = Vc[(k0 * KDIM1 + k1) * Npc + j];
            for (sctl::Integer i1 = 0; i1 < INTERP_ORDER; i1++) u[i1 * KDIM1 + k1] = b[i1] * v;
          }
          IVec uv[NU_MAX];
          for (sctl::Integer m = 0; m < NU; m++) uv[m] = IVec::LoadAligned(u + m * IVecLen);
          const sctl::Iterator<Real> R0 = MGrid[k0 * Ngrid + I_G2P[j]];
          for (sctl::Integer i0 = 0; i0 < INTERP_ORDER; i0++) {
            const IVec ai = IVec::Load1(&a[i0]);
            const sctl::Iterator<Real> R = R0 + i0 * PATCH_DIM * KDIM1;
            for (sctl::Integer m = 0; m < NU; m++) FMA(ai, uv[m], IVec::Load(&R[m * IVecLen])).Store(&R[m * IVecLen]);
          }
        }
      }
    }
  }

  if (density_area) { // the weights of the density times the area element, applied to the density
    for (sctl::Integer k0 = 0; k0 < KDIM0; k0++) {
      for (sctl::Long i = 0; i < Ngrid; i++) {
        for (sctl::Integer k1 = 0; k1 < KDIM1; k1++) MGrid[k0 * Ngrid + i][k1] *= Ga[i];
      }
    }
  }

  { // The corrections of the target, by rows of KDIM1 (see Precomp), padded with zeros
    const sctl::Long N = KDIM0 * Ngrid, Kp = tables.Kp;
    const sctl::Iterator<Real> M = MGrid_.begin() + trg * KDIM1 * Kp;
    for (sctl::Integer k1 = 0; k1 < KDIM1; k1++) {
      for (sctl::Long i = 0; i < N; i++) M[k1 * Kp + i] = MGrid[i][k1];
      for (sctl::Long i = N; i < Kp; i++) M[k1 * Kp + i] = 0;
    }
  }
}

template <class Real, sctl::Integer KDIM0, sctl::Integer KDIM1, sctl::Integer HedgehogOrder> void SingularCorrection<Real,KDIM0,KDIM1,HedgehogOrder>::operator()(sctl::Vector<Real>& U, const sctl::Vector<Real>& F) const {
  const sctl::Long Nloc = trg_t_.Dim();
  const sctl::Long dof = F.Dim() / (KDIM0 * Nt_ * Np_);
  SCTL_ASSERT(F.Dim() == dof * KDIM0 * Nt_ * Np_);
  sctl::ScratchBuf<Real> Uloc_buf(dof * KDIM1 * Ntrg_), Uglb_buf(dof * KDIM1 * Ntrg_); // see SurfaceOp::EvalSurfInteg
  sctl::Vector<Real> Uloc(Uloc_buf), Uglb(Uglb_buf);
  Uloc = 0;
  if (Nloc) {
    const Precomp& T = *tables_;
    const sctl::Long N = KDIM0 * T.Ngrid, Kp = T.Kp;
    const sctl::Integer Nthread = omp_get_max_threads();
    sctl::omp_par::parallel_for(Nthread, [this,Nloc,Nthread,&F,&Uloc,Kp,N,dof,&T](const sctl::Long tid) { // the targets i0 to i1
      // The density on the patch of a target, padded with zeros to Kp values; its dot with each row of the corrections
      sctl::ScratchBuf<Real> GF_buf(Kp);
      sctl::Vector<Real> GF(N, GF_buf.begin(), false);
      for (sctl::Long l = N; l < Kp; l++) GF_buf.begin()[l] = 0;
      const sctl::Long i0 = Nloc * (tid + 0) / Nthread, i1 = Nloc * (tid + 1) / Nthread;
      for (sctl::Long k = 0; k < dof; k++) {
        const sctl::Vector<Real> F_(KDIM0 * Nt_ * Np_, (sctl::Iterator<Real>)F.begin() + k * KDIM0 * Nt_ * Np_, false);
        for (sctl::Long i = i0; i < i1; i++) {
          SetPatch(GF, trg_t_[i], trg_p_[i], F_, Nt_, Np_, T.PATCH_DIM);
          const sctl::ConstIterator<Real> M = MGrid_.begin() + i * KDIM1 * Kp;
          Vec acc[KDIM1];
          for (sctl::Integer k1 = 0; k1 < KDIM1; k1++) acc[k1] = Vec::Zero();
          for (sctl::Long l = 0; l < Kp; l += VecLen) {
            const Vec g = Vec::LoadAligned(&GF_buf.begin()[l]);
            for (sctl::Integer k1 = 0; k1 < KDIM1; k1++) acc[k1] = FMA(g, Vec::LoadAligned(&M[k1 * Kp + l]), acc[k1]);
          }
          for (sctl::Integer k1 = 0; k1 < KDIM1; k1++) Uloc[(k * KDIM1 + k1) * Ntrg_ + trg_dsp_ + i] = sctl::reduce(acc[k1]);
        }
      }
    });
  }
  comm_.Allreduce(Uloc.begin(), Uglb.begin(), Uglb.Dim(), sctl::CommOp::SUM);
  if (U.Dim() != dof * KDIM1 * Ntrg_) { // Init U
    U.ReInit(dof * KDIM1 * Ntrg_);
    U = 0;
  }
  U += Uglb;
}

template <class Real, sctl::Integer KDIM0, sctl::Integer KDIM1, sctl::Integer HedgehogOrder> void SingularCorrection<Real,KDIM0,KDIM1,HedgehogOrder>::SetPatch(sctl::Vector<Real>& out, sctl::Long t0, sctl::Long p0, const sctl::Vector<Real>& in, sctl::Long Nt, sctl::Long Np, sctl::Integer PATCH_DIM) {
  SCTL_ASSERT(Nt >= PATCH_DIM);
  SCTL_ASSERT(Np >= PATCH_DIM);

  const sctl::Long Ngrid = PATCH_DIM * PATCH_DIM;
  sctl::Long dof = in.Dim() / (Nt * Np);
  SCTL_ASSERT(in.Dim() == dof * Nt * Np);
  SCTL_ASSERT(out.Dim() == dof * Ngrid);
  sctl::Integer tt0 = t0 - (PATCH_DIM - 1) / 2;
  sctl::Integer pp0 = p0 - (PATCH_DIM - 1) / 2;
  for (sctl::Long k = 0; k < dof; k++) {
    for (sctl::Long i = 0; i < PATCH_DIM; i++) {
      sctl::Long t = tt0 + i;
      if (t >= Nt) t = t - Nt;
      if (t < 0) t = t + Nt;
      sctl::ConstIterator<Real> in_ = in.begin() + (k * Nt + t) * Np;
      sctl::Iterator<Real> out_ = out.begin() + (k * PATCH_DIM + i) * PATCH_DIM;
      for (sctl::Long j = 0; j < PATCH_DIM; j++) {
        sctl::Long p = pp0 + j;
        if (p >= Np) p = p - Np;
        if (p < 0) p = p + Np;
        out_[j] = in_[p];
      }
    }
  }
}

}

#endif  //_SINGULAR_CORRECTION_HPP_
