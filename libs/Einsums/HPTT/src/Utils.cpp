//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

/*
  Copyright 2018 Paul Springer

  Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are
  met:

  1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.

  2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the
  documentation and/or other materials provided with the distribution.

  3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this
  software without specific prior written permission.

  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
  LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
  HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
  LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
  ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE
  USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

/**
 * @author: Paul Springer (springer@aices.rwth-aachen.de)
 */

#include <Einsums/Config/Namespace.hpp>
#include <Einsums/HPTT/Utils.hpp>

#include <cstddef>
#include <list>
#include <vector>

#include "Primes.hpp"

EINSUMS_NAMESPACE_BEGIN(hptt)

void get_prime_factors(int n, std::list<int> &primeFactors) {
    primeFactors.clear();

    /*
     * 1 is not a prime and zero is not prime.
     */
    if (n <= 1) {
        return;
    }

    int quotient = n;

    for (int prime : detail::int_primes) {
        while (quotient % prime == 0) {
            quotient /= prime;
            primeFactors.push_back(prime);
        }

        // Past sqrt(quotient), the remaining quotient is 1 or prime.
        if (prime * prime > quotient) {
            break;
        }
    }

    if (quotient != 1) {
        primeFactors.push_back(quotient);
    }
}

int find_pos(int value, int const *array, int n) {
    for (int i = 0; i < n; ++i)
        if (array[i] == value)
            return i;
    return -1;
}

void account_for_row_major(size_t const *sizeA, size_t const *outerSizeA, size_t const *outerSizeB, size_t const *offsetA,
                           size_t const *offsetB, int const *perm, size_t *tmpSizeA, size_t *tmpOuterSizeA, size_t *tmpOuterSizeB,
                           size_t *tmpOffsetA, size_t *tmpOffsetB, int *tmpPerm, int const dim, bool const useRowMajor) {
    for (int i = 0; i < dim; ++i) {
        int idx = i;
        if (useRowMajor) {
            idx        = dim - 1 - i; // reverse order
            tmpPerm[i] = dim - perm[idx] - 1;
        } else
            tmpPerm[i] = perm[i];
        tmpSizeA[i] = sizeA[idx];

        if (outerSizeA == nullptr)
            tmpOuterSizeA[i] = sizeA[idx];
        else
            tmpOuterSizeA[i] = outerSizeA[idx];
        if (outerSizeB == nullptr)
            tmpOuterSizeB[i] = sizeA[perm[idx]];
        else
            tmpOuterSizeB[i] = outerSizeB[idx];
        if (offsetA == nullptr)
            tmpOffsetA[i] = 0;
        else
            tmpOffsetA[i] = offsetA[idx];
        if (offsetB == nullptr)
            tmpOffsetB[i] = 0;
        else
            tmpOffsetB[i] = offsetB[idx];
    }
}

EINSUMS_NAMESPACE_END(hptt)
