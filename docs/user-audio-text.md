# 사용자 음성을 유지하는 보조 학습

프로젝트 루트에서 `bash scripts/train_spokenqa_user_audio.sh`로 실행한다. 기본 구간은 10,000 → 12,000스텝이며 출력은 `runs/lfm3_emilia_spokenqa_user_audio_from10k`이다. 중간 저장본은 `TRAIN_RESUME`으로 지정하고 반드시 같은 스크립트로 재개한다. 보조 목표는 이 실행 파일에서만 적용된다.

같은 배치의 공동 경로는 마스킹 0%, 보조 경로는 사용자 음성과 시간축을 유지하며 Assistant 음성을 제외하고 일반 텍스트 입력 임베딩을 30% 확률로 가린다. TensorBoard에서 `loss/joint`, `loss/user_audio_text`, `loss/total`을 확인한다. 총 손실은 공동 손실에 보조 손실의 0.3배를 더한다. 기존 검증 loss는 공동 경로만 평가한다.

## LFM3 텍스트 지식 보존 확인

원본 LFM3, 공동 학습 10,000스텝, 분기 학습 후 모델을 동일한 영어 질문으로 비교한다. 사용자 음성과 Assistant 음성을 모두 제외하고 원본 토크나이저와 동일한 텍스트 프롬프트를 사용한다. 공동 학습 모델에서는 학습된 텍스트 임베딩과 출력층을 사용한다.

- 학습에 쓰지 않은 사실형 문항과 허용 답안을 미리 고정한다. 일반 지식은 EmiliaDuplex 외부 문항으로도 확인한다.
- 모델별 정답률과 원본이 맞힌 문항 중 계속 맞힌 비율을 기록한다. 10,000스텝 이후 새로 틀린 문항과 회복한 문항도 따로 센다.
- 같은 스텝의 보조 손실 없는 대조군과 비교해 추가 학습량의 영향을 확인한다. 텍스트 지식 보존, 음성 조건 선택률, 자유 생성 답변의 유창성을 각각 보고한다.


## 동일 문항으로 비교하기

프로젝트 루트에서 각 run의 split과 체크포인트를 사용한다. 첫 실행에서 홀드아웃 입력을 준비한다.

```bash
BASE=runs/lfm3_emilia_spokenqa_full_joint_audio
AUX=runs/lfm3_emilia_spokenqa_user_audio_from10k
bash scripts/eval_spokenqa.sh smoke 10000 --run "$BASE"
bash scripts/eval_spokenqa.sh smoke 12000 --run "$AUX"
export NO_TORCH_COMPILE=1 NO_CUDA_GRAPH=1 USE_HUB_KERNELS=NO
python -m full_duplex.check_conditioning --run "$BASE" --step 10000
python -m full_duplex.check_conditioning --run "$AUX" --step 12000
```

각 run의 `spokenqa_v1/report.html`에서 음성을 비교한다. CPU 음성 조건 검사의 문항별 결과는 같은 디렉터리의 `conditioning_<step>.json`에 기록된다.
