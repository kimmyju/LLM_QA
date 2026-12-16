# 연구실 서버 실행자 인수인계

## 목표와 권한 범위

성균관대 자연어처리 기말 과제에 사용할 Qwen/Qwen2.5-1.5B-Instruct의 LoRA 설정을 비교한다. 배정받은 GPU 한 장에서 smoke 실행 후 grid 6개를 순차 수행하고, 후보별 생성 결과와 재현용 노트북을 전달한다. 디렉터리별 책임은 [README](README.md)에 있다.

- 13주차까지의 개념을 한국어 1~2문장, 공백 기준 30어절 이내로 답한다. 공개 10개와 비공개 10개가 채점되며 LLM과 교수자 비중은 각 50%다.
- 검색 증강, 테스트 질문별 정답 반환, 외부 모델 호출, 비공개 문항 추정 답안 주입, 다른 학생 코드 복사를 금지한다. 질문 순서대로 문자열 리스트 answers만 만든다.
- 다른 사용자의 프로세스와 캐시를 변경하지 않는다. GPU 배정, W&B 대상 계정 또는 네트워크 접근이 불명확하면 해당 단계에서 멈추고 보고한다. 유료 자원 추가, 원격 저장소 변경, 모델 공개와 제출은 실행자 범위에서 제외한다.
- 이 저장소는 공개다. 키, 개인 경로, 계정 자료, 원본 수업자료, 실행 로그, 모델을 커밋하지 않는다. W&B에는 설정과 수치 지표를 보낸다. SDK가 시스템 정보와 콘솔 로그를 수집할 수 있으므로 로그에 비밀값을 출력하지 않는다.

## 1. 새 셸에서 설치

Linux, Python 3.11, CUDA GPU 한 장 기준이다. 다른 프로젝트 가상환경을 재사용하지 않는다. 설치 전에 GPU 종류, 드라이버, 디스크 여유 공간을 확인한다. 모델 캐시와 전체 모델 병합본 및 임시 압축 해제본을 위한 공간도 필요하다.

```bash
git clone https://github.com/kimmyju/LLM_QA.git
cd LLM_QA
git rev-parse HEAD
nvidia-smi
df -h .
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

스케줄러가 지정한 CUDA_VISIBLE_DEVICES는 유지한다. 직접 선택해야 한다면 할당된 번호로 설정한 후 아래를 실행한다. 드라이버가 설치된 torch 빌드와 맞지 않으면 호환 CUDA용 동일 버전 PyTorch wheel을 설치하고 변경 내용을 기록한다.

```bash
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
mkdir -p outputs
python -m pip freeze > outputs/installed.txt
```

## 2. W&B 격리와 1스텝 확인

대상은 정확히 **LLM_Course work** 한 곳이다. 공백과 대소문자를 유지한다. 프로젝트가 없으면 최초 온라인 실행에서 생성을 요청하며 동일 이름이 존재하면 그곳을 사용한다. 기존 실험과 섞이면 안 되는 경우 대상 entity에 동명 프로젝트가 없는지 먼저 확인한다. Entity는 본인에게 허가된 W&B 계정이나 팀의 URL 식별자다. 키는 로그인 프롬프트나 서버 비밀 저장소로 제공한다.

```bash
wandb login
read -rp 'W&B entity: ' WANDB_ENTITY
export WANDB_ENTITY
export WANDB_PROJECT='LLM_Course work'
python train.py --smoke
```

다른 프로젝트, 잘못된 계정, 오프라인 모드, 외부 sweep ID, 인증 실패 시 임의의 대체 이름으로 진행하지 않는다. 새 셸에서는 가상환경과 entity 설정을 다시 적용한다. smoke는 한 optimizer step과 dev 2개, 어댑터 재로딩과 생성 2개를 검사한다. W&B 링크의 계정과 프로젝트, 로컬 result.json, 정상 답변을 확인한 뒤 본 실험으로 넘어간다. smoke 결과는 순위에서 자동 제외된다.

## 3. 순차 비교

```bash
python sweep.py create
```

출력된 짧은 ID를 사용한다. 다음 명령은 한 번에 한 프로세스씩 최대 6개 실행한다.

```bash
read -rp 'Sweep ID: ' SID
python sweep.py agent "$SID" --count 6
python select_run.py
```

- 생성은 한 번만 한다. 재접속 시 outputs/sweeps 아래 동일 entity의 manifest를 유지하고 같은 ID에 남은 수만 지정한다. 다른 서버로 옮기면 manifest도 전달한다. 중단된 개별 trial은 자동 체크포인트 재개를 지원하지 않는다.
- lr은 0.00005, 0.0001, 0.0002이고 rank는 8, 16이다. 기본값인 lr 0.0001과 rank 16 조합을 포함한다. 별도 기준 실행이 필요한 경우에만 python train.py를 실행한다. 다른 설정은 python train.py --config configs/base.json 형식으로 전체 JSON 파일을 지정한다.
- alpha는 rank의 두 배, dropout 0.05, attention 및 MLP 7개 투영층, FP16 기본 모델과 FP32 어댑터, AdamW, seed 42다. 배치 2와 누적 4로 유효 배치 8, 에폭당 410개와 52회 갱신 시도, 5에폭 총 260회다. 마지막 그룹은 2개다. 손실은 실제 응답 토큰 수로 가중한다.
- W&B 최소화 대상은 best_dev_nll이다. epoch별 train_nll, dev_nll, skipped, peak_gib와 학습 종료 후 public_exact, raw_over_30을 기록한다. 실패나 누락이 있으면 6개 조합의 실제 완료 여부를 따로 보고한다.

## 4. 결과 검토와 선택

outputs/runs/실행ID 폴더 안의 파일을 확인한다.

| 파일 | 확인할 내용 |
| --- | --- |
| environment.json, config.json | Git HEAD, 데이터 해시, GPU, 패키지, 모델 revision, 실제 설정 |
| train.jsonl | 응답 전용 학습에 쓴 메시지와 copies |
| history.jsonl, adapter/ | 에폭별 손실과 검증 최저점 어댑터 |
| predictions.json | 공개 10개와 dev 24개의 원문 생성, 길이 정리 결과, 참고 답변 |
| result.json | 재로딩과 생성까지 성공한 실행의 요약 |

손실이 낮은 후보부터 검토하되, 평가 전에 같은 코드·데이터·모델 revision과 동일한 비교 조건인지 확인한다. 로컬 순위는 동일 데이터의 기존 완주 실험도 포함한다. 답변이 잘리거나 공개 문제에 오류가 있으면 함께 기록한다. 완전 일치율은 실제 채점 점수가 아니다. audit 10개는 선택 완료 전에 비교에 쓰지 않는다.

```bash
read -rp 'Selected run ID: ' RID
python select_run.py --choose "$RID"
python build_colab.py
```

outputs/selected.json과 dist/train.ipynb가 생성된다. 설정은 원래 전체 에폭 수를 보존한다. 최적 에폭까지만 재실행하면 cosine 스케줄이 바뀐다. 선택 후 서버에서도 전체 ZIP 재로딩을 확인할 때만 python export_model.py를 실행한다. 모델은 자동 업로드되지 않는다.

## 5. 중단 조건과 전달 사항

- OOM은 다른 작업을 종료하지 않고 할당·점유를 확인한다. micro 1, accum 8로 바꾸면 유효 배치는 같지만 별도 조건으로 표시하고 동일 설정을 다시 비교한다.
- NaN, 전체 갱신 건너뜀, 잘못된 W&B 경로, 모델 재로딩 실패, 빈 답변은 해당 실행의 실패로 처리한다. 실패 지점과 민감정보를 지운 오류를 보고한다.
- 전달할 내용은 Git SHA, 데이터 해시, 기본 모델 revision, 설치 환경, GPU, 프로젝트·sweep 링크, 조합별 run ID·최적 에폭·dev NLL·공개 일치율·길이 초과 수·최대 메모리, 주요 오답과 추천 사유다. 후보의 predictions.json과 선택한 설정 및 dist/train.ipynb를 소유자에게 전달한다.
- 서버 결과만으로 Colab 재현이나 채점 점수를 보장하지 않는다. [마지막 제출 절차](colab/README.md)를 따른다.
