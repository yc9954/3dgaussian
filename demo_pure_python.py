#!/usr/bin/env python3
"""
Pure Python Demo: 외부 라이브러리 없이 작동
No AI, No ML, No Training - Pure Algorithm
"""

import random
from pathlib import Path

class Point3D:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

    def __repr__(self):
        return f"({self.x:.2f}, {self.y:.2f}, {self.z:.2f})"

class SimpleScene:
    def __init__(self):
        self.points = []

    def add_point(self, x, y, z):
        self.points.append(Point3D(x, y, z))

    def get_bounds(self):
        if not self.points:
            return None, None

        min_x = min(p.x for p in self.points)
        max_x = max(p.x for p in self.points)
        min_y = min(p.y for p in self.points)
        max_y = max(p.y for p in self.points)
        min_z = min(p.z for p in self.points)
        max_z = max(p.z for p in self.points)

        return Point3D(min_x, min_y, min_z), Point3D(max_x, max_y, max_z)

    def __len__(self):
        return len(self.points)

def create_virtual_room(width=5, depth=5, height=3):
    """가상의 방 생성 (학습 없음, 단순 생성)"""
    scene = SimpleScene()

    print(f"   Creating room: {width}x{depth}x{height}m")

    # 바닥 (1000개 포인트)
    for _ in range(1000):
        x = random.uniform(0, width)
        y = random.uniform(0, depth)
        z = random.uniform(0, 0.1)
        scene.add_point(x, y, z)

    # 벽들 (각 벽 200개 포인트)
    for _ in range(200):
        # 벽 1 (x=0)
        scene.add_point(random.uniform(0, 0.1), random.uniform(0, depth), random.uniform(0, height))
        # 벽 2 (x=width)
        scene.add_point(random.uniform(width-0.1, width), random.uniform(0, depth), random.uniform(0, height))
        # 벽 3 (y=0)
        scene.add_point(random.uniform(0, width), random.uniform(0, 0.1), random.uniform(0, height))
        # 벽 4 (y=depth)
        scene.add_point(random.uniform(0, width), random.uniform(depth-0.1, depth), random.uniform(0, height))

    return scene

def find_empty_space(scene, grid_resolution=0.5):
    """
    빈 공간 찾기
    순수 알고리즘 - AI 없음!
    """
    print(f"   Grid resolution: {grid_resolution}m")

    # 공간 범위 구하기
    min_b, max_b = scene.get_bounds()

    # 그리드 생성
    x_cells = int((max_b.x - min_b.x) / grid_resolution) + 1
    y_cells = int((max_b.y - min_b.y) / grid_resolution) + 1
    z_cells = int((max_b.z - min_b.z) / grid_resolution) + 1

    print(f"   Grid size: {x_cells}x{y_cells}x{z_cells} = {x_cells*y_cells*z_cells} cells")

    # 점유된 셀 찾기
    occupied = set()
    for p in scene.points:
        ix = int((p.x - min_b.x) / grid_resolution)
        iy = int((p.y - min_b.y) / grid_resolution)
        iz = int((p.z - min_b.z) / grid_resolution)
        occupied.add((ix, iy, iz))

    print(f"   Occupied cells: {len(occupied)}/{x_cells*y_cells*z_cells}")

    # 빈 셀 찾기 (바닥 근처)
    empty_cells = []
    for ix in range(x_cells):
        for iy in range(y_cells):
            for iz in range(min(5, z_cells)):  # 바닥 근처만
                if (ix, iy, iz) not in occupied:
                    empty_cells.append((ix, iy, iz))

    if not empty_cells:
        raise ValueError("No empty space!")

    print(f"   Empty cells near floor: {len(empty_cells)}")

    # 중앙에 가까운 빈 공간 선택
    center_x = x_cells / 2
    center_y = y_cells / 2

    best_cell = min(empty_cells, key=lambda c: (c[0]-center_x)**2 + (c[1]-center_y)**2)

    # 그리드 좌표 → 월드 좌표
    world_x = best_cell[0] * grid_resolution + min_b.x
    world_y = best_cell[1] * grid_resolution + min_b.y
    world_z = best_cell[2] * grid_resolution + min_b.z

    return Point3D(world_x, world_y, world_z)

def place_object(position, size=1.0, num_points=500):
    """객체 배치 (단순 큐브)"""
    scene = SimpleScene()

    for _ in range(num_points):
        x = position.x + random.uniform(-size/2, size/2)
        y = position.y + random.uniform(-size/2, size/2)
        z = position.z + random.uniform(0, size)
        scene.add_point(x, y, z)

    return scene

def main():
    print("=" * 70)
    print(" 학습 없는 3D 객체 자동 배치 데모")
    print(" No AI, No ML, No Training - Pure Geometric Algorithm")
    print("=" * 70)

    # 1. 가상 방 생성
    print("\n[Step 1] Creating virtual room...")
    room = create_virtual_room(width=5, depth=5, height=3)
    print(f"   ✓ Created {len(room)} background points")

    # 2. 빈 공간 찾기
    print("\n[Step 2] Finding empty space (pure algorithm)...")
    empty_pos = find_empty_space(room, grid_resolution=0.3)
    print(f"   ✓ Found position: {empty_pos}")

    # 3. 객체 배치
    print("\n[Step 3] Placing object...")
    obj = place_object(empty_pos, size=1.0, num_points=500)
    print(f"   ✓ Created {len(obj)} object points")

    # 4. 씬 병합
    print("\n[Step 4] Merging scene...")
    final_scene = SimpleScene()
    final_scene.points = room.points + obj.points
    print(f"   ✓ Total points: {len(final_scene)}")

    # 5. 저장
    print("\n[Step 5] Saving result...")
    Path("output").mkdir(exist_ok=True)

    with open("output/demo_result.txt", "w") as f:
        f.write(f"# Total points: {len(final_scene)}\n")
        f.write("# Format: x y z\n")
        for p in final_scene.points:
            f.write(f"{p.x:.3f} {p.y:.3f} {p.z:.3f}\n")

    print("   ✓ Saved to: output/demo_result.txt")

    # 통계
    print("\n" + "=" * 70)
    print(" RESULTS")
    print("=" * 70)
    print(f" Background points:  {len(room)}")
    print(f" Object points:      {len(obj)}")
    print(f" Total points:       {len(final_scene)}")
    print(f" Object position:    {empty_pos}")
    print("=" * 70)

    print("\n✓ 이 전체 과정은:")
    print("  - AI 모델 사용 안 함")
    print("  - 기계학습 안 함")
    print("  - 학습 데이터 필요 없음")
    print("  - 순수 기하학적 알고리즘만 사용")
    print("\n  단순히:")
    print("  1. 3D 공간을 그리드로 나눔")
    print("  2. 점유된 셀 표시")
    print("  3. 빈 셀 찾기")
    print("  4. 객체 배치")
    print("  5. 데이터 합치기")
    print("=" * 70)

if __name__ == '__main__':
    main()
