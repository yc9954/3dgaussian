#!/usr/bin/env python3
"""
Simple Demo: 학습 없이 작동하는 최소 버전
Pure geometric reasoning, no AI models
"""

import numpy as np
from pathlib import Path

# 간단한 GaussianSplat 클래스
class SimpleGaussianSplat:
    def __init__(self, xyz, rgb):
        self.xyz = xyz
        self.rgb = rgb

    def get_bounds(self):
        return np.min(self.xyz, axis=0), np.max(self.xyz, axis=0)

    def __len__(self):
        return len(self.xyz)

# 간단한 Occupancy Grid
class SimpleOccupancyGrid:
    def __init__(self, min_bound, max_bound, resolution=0.1):
        self.min_bound = np.array(min_bound)
        self.max_bound = np.array(max_bound)
        self.resolution = resolution

        # 그리드 크기 계산
        self.grid_size = np.ceil((self.max_bound - self.min_bound) / resolution).astype(int)
        self.grid = np.zeros(self.grid_size, dtype=bool)

        print(f"Grid size: {self.grid_size} cells")

    def mark_occupied(self, points):
        """포인트를 그리드에 표시"""
        # 월드 좌표 → 그리드 인덱스
        grid_coords = ((points - self.min_bound) / self.resolution).astype(int)
        grid_coords = np.clip(grid_coords, 0, self.grid_size - 1)

        # 점유 표시
        self.grid[grid_coords[:, 0], grid_coords[:, 1], grid_coords[:, 2]] = True

        print(f"Occupied cells: {np.sum(self.grid)}/{np.prod(self.grid_size)}")

    def find_empty_center(self):
        """빈 공간의 중심 찾기 (가장 간단한 방법)"""
        # 빈 셀 찾기
        empty_cells = np.argwhere(~self.grid)

        if len(empty_cells) == 0:
            raise ValueError("No empty space found!")

        # 빈 셀들의 중심
        center_idx = np.mean(empty_cells, axis=0).astype(int)

        # 그리드 인덱스 → 월드 좌표
        center_world = center_idx * self.resolution + self.min_bound

        return center_world

def demo_no_training():
    """학습 없는 데모"""
    print("=" * 60)
    print("DEMO: 100% 학습 없는 객체 배치")
    print("=" * 60)

    # 1. 가상의 Gaussian Splat 씬 생성 (5x5x3m 방)
    print("\n[1] Creating virtual room (5x5x3m)...")

    # 바닥 포인트 (z ≈ 0)
    floor = np.random.rand(5000, 3) * [5, 5, 0.1]

    # 벽 포인트
    wall1 = np.random.rand(2000, 3) * [0.1, 5, 3]  # x=0
    wall2 = np.random.rand(2000, 3) * [0.1, 5, 3] + [4.9, 0, 0]  # x=5
    wall3 = np.random.rand(2000, 3) * [5, 0.1, 3]  # y=0
    wall4 = np.random.rand(2000, 3) * [5, 0.1, 3] + [0, 4.9, 0]  # y=5

    # 합치기
    scene_points = np.vstack([floor, wall1, wall2, wall3, wall4])
    scene_colors = np.random.rand(len(scene_points), 3) * 0.5 + 0.5

    splat = SimpleGaussianSplat(scene_points, scene_colors)
    print(f"   Scene points: {len(splat)}")

    # 2. Occupancy Grid 생성
    print("\n[2] Creating occupancy grid...")
    min_b, max_b = splat.get_bounds()
    grid = SimpleOccupancyGrid(min_b, max_b, resolution=0.2)
    grid.mark_occupied(splat.xyz)

    # 3. 빈 공간 찾기 (순수 알고리즘)
    print("\n[3] Finding empty space (no AI, pure algorithm)...")
    empty_position = grid.find_empty_center()
    print(f"   Best position: {empty_position}")

    # 4. 객체 배치 (간단한 큐브)
    print("\n[4] Placing object at empty position...")
    object_size = 1.0  # 1m cube
    object_points = np.random.rand(1000, 3) * object_size + empty_position - object_size/2
    object_colors = np.ones((1000, 3)) * [0.8, 0.3, 0.3]  # 빨간색

    # 5. 씬 병합
    print("\n[5] Merging scene...")
    merged_points = np.vstack([scene_points, object_points])
    merged_colors = np.vstack([scene_colors, object_colors])

    final_splat = SimpleGaussianSplat(merged_points, merged_colors)
    print(f"   Final scene: {len(final_splat)} points")

    # 6. 결과 저장 (간단한 텍스트 형식)
    print("\n[6] Saving result...")
    Path("output").mkdir(exist_ok=True)

    np.savetxt("output/demo_scene.txt",
               np.hstack([merged_points, merged_colors]),
               header=f"x y z r g b - {len(final_splat)} points")

    print("   ✓ Saved to: output/demo_scene.txt")

    # 통계
    print("\n" + "=" * 60)
    print("STATISTICS")
    print("=" * 60)
    print(f"Total points:      {len(final_splat)}")
    print(f"Background points: {len(scene_points)}")
    print(f"Object points:     {len(object_points)}")
    print(f"Object position:   {empty_position}")
    print(f"Grid resolution:   {grid.resolution}m")
    print(f"Occupied ratio:    {np.sum(grid.grid) / np.prod(grid.grid_size) * 100:.1f}%")

    print("\n" + "=" * 60)
    print("이 전체 과정에서 AI 모델이나 학습이 사용되지 않았습니다!")
    print("순수 기하학적 알고리즘만 사용했습니다.")
    print("=" * 60)

if __name__ == '__main__':
    demo_no_training()
