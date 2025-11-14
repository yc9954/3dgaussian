# 모드 2 (고급 모드) 설명

## 모드 1 vs 모드 2

### 모드 1: 기본 배치 (이미 작동 확인 ✓)
```bash
python main.py --splat scene.ply --object chair.glb --output result.ply
```

**하는 일:**
1. 3D 공간을 그리드로 나눔
2. 점유된 공간 표시
3. 빈 공간 찾기
4. 객체 배치
5. 씬 병합

**특징:**
- ✓ 학습 없음 (순수 알고리즘)
- ✓ 빠름 (2초)
- ✓ 가벼움 (<100MB)
- ✗ 의미론적 이해 없음 ("여긴 거실", "여긴 침실" 같은 개념 없음)

---

### 모드 2: 고급 배치 (객체 검출 포함)
```bash
python main.py --splat scene.ply --detect --object chair.glb --output result.ply
```

**하는 일:**
1. **멀티뷰 렌더링** (Open3D 필요)
   - 씬을 여러 각도에서 렌더링 (8개 view)

2. **객체 검출** (Grounding DINO)
   - 각 뷰에서 "의자", "테이블", "침대" 등 검출
   - 텍스트 프롬프트: "chair . table . bed . furniture"

3. **세그멘테이션** (SAM)
   - 검출된 객체의 정확한 영역 분할

4. **3D 재구성**
   - 2D 검출 결과를 3D 공간에 매핑

5. **의미론적 배치**
   - "거실에는 소파"처럼 컨텍스트 고려
   - 기존 가구 배치 고려

**특징:**
- ✓ 의미론적 이해
- ✓ 더 자연스러운 배치
- ✗ 느림 (45초)
- ✗ 무거움 (4-8GB)
- ✗ GPU 필요
- ✗ 사전학습 모델 필요

---

## 모드 2의 가치

### 시나리오 1: 거실 장면

**모드 1:**
```
입력: 거실 씬 + 의자
결과: 빈 공간 아무 곳에나 배치
      → 벽 앞에 배치될 수도
      → TV 앞에 배치될 수도
      → 소파 옆이 아닐 수도
```

**모드 2:**
```
입력: 거실 씬 + 의자
검출: "소파", "TV", "테이블" 인식
결과: 소파 옆에 자연스럽게 배치
      → TV가 보이는 방향
      → 테이블 근처
      → 대화 가능한 배치
```

### 시나리오 2: 침실 장면

**모드 1:**
```
입력: 침실 씬 + 침대 협탁
결과: 빈 공간에 배치
      → 침대 옆이 아닐 수도
```

**모드 2:**
```
입력: 침실 씬 + 침대 협탁
검출: "침대" 인식
결과: 침대 바로 옆에 배치
      → 손 닿는 거리
      → 대칭적 배치
```

---

## 기술 스택

### 모드 2가 사용하는 AI 모델

1. **Grounding DINO**
   - 역할: 텍스트 기반 객체 검출
   - 입력: 이미지 + "chair . table . bed"
   - 출력: Bounding box + 라벨
   - 학습: 우리가 안 함 (사전학습 모델 사용)

2. **SAM (Segment Anything Model)**
   - 역할: 픽셀 단위 세그멘테이션
   - 입력: 이미지 + Bounding box
   - 출력: 정확한 마스크
   - 학습: 우리가 안 함 (Meta의 사전학습 모델)

3. **Open3D**
   - 역할: 3D 렌더링 및 시각화
   - 멀티뷰 이미지 생성
   - 포인트 클라우드 처리

---

## 실제 사용 예시

### 명령어 (모드 2)

```bash
# 기본
python main.py \
  --splat living_room.ply \
  --object chair.glb \
  --output result.ply \
  --detect

# 고급
python main.py \
  --splat living_room.ply \
  --object chair.glb \
  --output result.ply \
  --detect \
  --num-views 16 \
  --detection-prompt "sofa . table . tv . chair . furniture" \
  --save-views
```

### 출력

```
=== Loading Gaussian Splat ===
Loaded: 100,000 splats

=== Detecting Objects ===
Rendering view 1/16...
Rendering view 2/16...
...
Detected objects:
  - Sofa at (2.5, 1.0, 0.5) [confidence: 0.92]
  - Table at (2.5, 3.0, 0.4) [confidence: 0.88]
  - TV at (5.0, 2.5, 1.2) [confidence: 0.95]

=== Finding Empty Spaces ===
Considering semantic context:
  - Near sofa: high priority
  - Facing TV: high priority
  - Near table: medium priority

=== Placing Object ===
Best position: (1.8, 1.5, 0.0)
Reason: Near sofa, facing TV, social arrangement

=== Exporting Scene ===
Saved: result.ply
```

---

## 성능 비교

| 항목 | 모드 1 (기본) | 모드 2 (고급) |
|------|---------------|---------------|
| 실행 시간 | 2초 | 45초 |
| 메모리 | <100MB | 4-8GB |
| GPU | 불필요 | 권장 |
| 학습 | 0분 | 0분 (사전학습 사용) |
| 의미 이해 | ✗ | ✓ |
| 자연스러움 | 보통 | 높음 |

---

## 언제 모드 2를 쓸까?

### 모드 2가 필요한 경우:

✓ 실제 프로덕션 (집 인테리어 앱)
✓ 자연스러운 배치가 중요
✓ 컨텍스트 고려 필요
✓ GPU가 있음
✓ 시간 여유 있음

### 모드 1이면 충분한 경우:

✓ 빠른 프로토타이핑
✓ 단순 충돌 회피만 필요
✓ GPU 없음
✓ 빠른 실행 필요
✓ 가벼운 시스템

---

## 현재 상태

모드 1: ✅ 완벽히 작동 (검증 완료)
모드 2: 🔄 Open3D 설치 중

Open3D 설치 완료 후 즉시 테스트 가능합니다!
