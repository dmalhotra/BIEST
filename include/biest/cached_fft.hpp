// Copyright (C) 2018-2026 The Simons Foundation, Inc. and the BIEST authors (see NOTICE)
// Author: Dhairya Malhotra
// SPDX-License-Identifier: Apache-2.0

#ifndef _CACHED_FFT_HPP_
#define _CACHED_FFT_HPP_

#include <map>
#include <memory>
#include <tuple>

#include <sctl.hpp>

namespace biest {

namespace detail_fft {

  /**
   * Returns the FFT of howmany 1D transforms of n points of the given type, or with n1 > 0 of 2D transforms of n x n1
   * points, on one thread. It is set up on the first call and kept until the program ends, for all callers and all
   * threads: the execution of a plan is thread safe.
   */
  template <class Real> const sctl::FFT<Real>& CachedFFT(const sctl::FFT_Type type, const sctl::Long howmany, const sctl::Long n, const sctl::Long n1 = 0) {
    using Key = std::tuple<sctl::Integer, sctl::Long, sctl::Long, sctl::Long>;
    static auto* plans = new std::map<Key, std::unique_ptr<sctl::FFT<Real>>>(); // never freed: a plan may be in use until the program ends
    const sctl::FFT<Real>* fft;
    #pragma omp critical(BIEST_CachedFFT)
    {
      auto& plan = (*plans)[Key((sctl::Integer)type, howmany, n, n1)];
      if (!plan) {
        plan.reset(new sctl::FFT<Real>());
        sctl::StaticArray<sctl::Long,2> dim{n, n1};
        plan->Setup(type, howmany, sctl::Vector<sctl::Long>(n1 ? 2 : 1, dim, false), 1);
      }
      fft = plan.get();
    }
    return *fft;
  }

}

}

#endif  //_CACHED_FFT_HPP_
