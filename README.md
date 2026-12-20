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
