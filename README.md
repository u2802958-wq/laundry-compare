# 세탁물 입고·출고 비교 (인식 서버)

기숙사 호실 통 사진으로 입고(IN)와 출고(OUT) 때 옷의 종류·개수·색을 비교해 빠진 옷과 남의 옷을 알려준다.
옷 탐지, 옷 특징 비교, 호실 글씨 읽기를 이 서버가 맡는다.

## Google Cloud Run에 올리기 (Cloud Shell)

```bash
git clone https://github.com/u2802958-wq/laundry-compare.git
cd laundry-compare
gcloud config set project laundry-compare
gcloud run deploy laundry-api --source . --region asia-northeast3 \
  --port 7860 --memory 2Gi --cpu 2 --max-instances 1 --allow-unauthenticated
```

- 기능을 켤지 물으면 `y`.
- 끝나면 나오는 `Service URL` 이 서버 주소다.
- 모델 조각(`server/parts/*.zip`)은 시작할 때 `models/` 로 복원된다(sha256 검증).
- 서버가 꺼지면 서버 안에 저장한 기록은 지워질 수 있다.

## 새 버전으로 다시 올리기 (Cloud Shell)

```bash
cd ~/laundry-compare && git pull
gcloud run deploy laundry-api --source . --region asia-northeast3 --port 7860 --memory 2Gi --cpu 2 --max-instances 1 --allow-unauthenticated
```

## BAZE 앱이 쓰는 기능 (/engine/*, 저장 없음)

- `GET /engine/status`: 모델·호실 목록·기본 설정
- `POST /engine/detect`: 사진 한 장의 옷 박스 (실시간 표시)
- `POST /engine/capture`: 정지 프레임 여러 장 → 종류별 최빈값, 대표 프레임 박스, 비교용 특징
- `POST /engine/features`: 사람이 고친 박스로 비교용 특징 다시 구하기
- `POST /engine/room/read`: 호실 글씨 읽기 (방향이 돌아가 있으면 돌려서 읽음)
- `POST /engine/compare`: BAZE 앱이 보낸 입고·출고 옷 목록 비교

입고·출고 기록은 BAZE 앱에만 저장하고, 이 서버는 계산만 한다.
