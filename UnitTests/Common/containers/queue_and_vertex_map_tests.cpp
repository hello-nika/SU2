/*!
 * \file queue_and_vertex_map_tests.cpp
 * \brief Unit tests for CFastFindAndEraseQueue and CVertexMap.
 * \version 8.6.0 "Harrier"
 *
 * SU2 Project Website: https://su2code.github.io
 *
 * The SU2 Project is maintained by the SU2 Foundation
 * (http://su2foundation.org)
 *
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 *
 * SU2 is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * SU2 is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with SU2. If not, see <http://www.gnu.org/licenses/>.
 */

#include "catch.hpp"
#include "../../../Common/include/containers/CFastFindAndEraseQueue.hpp"
#include "../../../Common/include/containers/CVertexMap.hpp"

TEST_CASE("CFastFindAndEraseQueue operations and cleanup", "[Containers]") {
  SECTION("Range construction, front advancement, and missing erase") {
    CFastFindAndEraseQueue<unsigned long, 999999UL, 2> queue(5);
    REQUIRE(queue.size() == 5);
    REQUIRE_FALSE(queue.empty());
    REQUIRE(queue.front() == 0);

    REQUIRE_FALSE(queue.findAndErase(42));
    REQUIRE(queue.findAndErase(0));
    REQUIRE(queue.size() == 4);
    REQUIRE(queue.front() == 1);

    /* Second erase hits CleanupThreshold == 2 and compacts internal vector. */
    REQUIRE(queue.findAndErase(3));
    REQUIRE(queue.size() == 3);
    REQUIRE(queue.front() == 1);

    std::vector<unsigned long> remaining(queue.begin(), queue.end());
    REQUIRE(remaining == std::vector<unsigned long>{1, 2, 4});
  }

  SECTION("Push back on default-constructed queue and drain to empty") {
    CFastFindAndEraseQueue<unsigned long, 999999UL, 3> queue;
    REQUIRE(queue.empty());
    REQUIRE_FALSE(queue.findAndErase(1));

    queue.push_back(10);
    queue.push_back(20);
    queue.push_back(30);
    REQUIRE(queue.size() == 3);
    REQUIRE(queue.front() == 10);

    REQUIRE(queue.findAndErase(20));
    REQUIRE(queue.findAndErase(10));
    REQUIRE(queue.front() == 30);
    REQUIRE(queue.findAndErase(30));
    REQUIRE(queue.empty());
  }
}

TEST_CASE("CVertexMap mapping, invalidation, and rebuild", "[Containers]") {
  CVertexMap<unsigned> vmap;
  REQUIRE_FALSE(vmap.GetIsValid());

  vmap.Reset(6);
  REQUIRE(vmap.GetIsValid());
  REQUIRE(vmap.GetnVertex() == 0);

  /* Setting vertices out of order still assigns indices in ascending point order. */
  REQUIRE_FALSE(vmap.SetIsVertex(4, true));
  REQUIRE_FALSE(vmap.GetIsValid());
  vmap.SetIsVertex(1, true);
  vmap.SetIsVertex(5, true);

  /* Re-setting an existing status leaves validity unchanged. */
  vmap.Build();
  REQUIRE(vmap.GetIsValid());
  REQUIRE(vmap.GetnVertex() == 3);
  REQUIRE(vmap.SetIsVertex(1, true));

  REQUIRE(vmap.GetIsVertex(1));
  REQUIRE_FALSE(vmap.GetIsVertex(2));

  unsigned long idx = 1;
  REQUIRE(vmap.GetVertexIndex(idx));
  REQUIRE(idx == 0);

  idx = 4;
  REQUIRE(vmap.GetVertexIndex(idx));
  REQUIRE(idx == 1);

  idx = 5;
  REQUIRE(vmap.GetVertexIndex(idx));
  REQUIRE(idx == 2);

  idx = 3;
  REQUIRE_FALSE(vmap.GetVertexIndex(idx));

  /* Unmarking a vertex invalidates and rebuilds sequentially. */
  REQUIRE_FALSE(vmap.SetIsVertex(4, false));
  REQUIRE(vmap.Build() == 2);
  idx = 5;
  REQUIRE(vmap.GetVertexIndex(idx));
  REQUIRE(idx == 1);
}
