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

#include <Einsums/Config/Namespace.hpp>
#include <Einsums/HPTT/ComputeNode.hpp>
#include <Einsums/HPTT/Plan.hpp>
#include <Einsums/HPTT/Utils.hpp>

#include <utility>

EINSUMS_NAMESPACE_BEGIN(hptt)

Plan::Plan(std::vector<int> loopOrder, std::vector<int> numThreadsAtLoop)
    : _rootNodes(), _loopOrder(std::move(loopOrder)), _numThreadsAtLoop(numThreadsAtLoop) {
    _numTasks = 1;
    for (auto nt : numThreadsAtLoop)
        _numTasks *= nt;
    _rootNodes.resize(_numTasks);
}

ComputeNode const *Plan::get_root_node(int threadId) const {
    return &_rootNodes.at(threadId);
}
ComputeNode *Plan::get_root_node(int threadId) {
    return &_rootNodes.at(threadId);
}

void Plan::print() const {
    print_vector(_loopOrder, "LoopOrder");
    print_vector(_numThreadsAtLoop, "Parallelization");
}

int Plan::get_num_tasks() const {
    return _rootNodes.size();
}

EINSUMS_NAMESPACE_END(hptt)
