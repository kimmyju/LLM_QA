# LLM_QA

Qwen2.5-1.5B-Instruct를 한국어 자연어처리 단답형 문답으로 미세 튜닝한다. 단일 GPU 서버에서 설정을 비교하고 선택한 설정으로 Colab T4에서 처음부터 재학습하는 프로젝트다.

**[서버 실행자 명세](RUNNER.md)** 에 설치, 로그인, 실행 순서, 결과 보고 형식과 중단 조건을 정리했다. **[Colab 제출 절차](colab/README.md)** 에서 공유 모델과 제출물 검증을 확인할 수 있다.

| 경로 | 역할 |
| --- | --- |
| requirements.txt / requirements-colab.txt | 서버 전체 의존성과 Colab 공통 패키지 |
| configs/base.json / sweep.json | 기준 학습 설정과 6개 조합의 W&B grid |
| data/train.jsonl | 원문 195개와 질문 변형 195개. public 필드가 참인 10개만 에폭당 3회 노출 |
| data/dev.jsonl / audit.jsonl | 체크포인트 선택용 24개와 선택 후 점검용 10개 |
| qa/data.py | 정규화 중복 검사, 채팅 형식 구성, 응답·EOS 외 레이블 마스킹 |
| qa/engine.py | LoRA 학습, 토큰별 평균 손실, 최적 어댑터 저장과 재로딩 |
| qa/inference.py | 공통 시스템 지시, greedy 생성, 길이 정리 |
| qa/model_io.py / export.py | 교수자 템플릿 기반 ZIP 검사, 로딩, 전체 모델 병합과 검증 |
| qa/tracking.py | 계정·프로젝트 및 sweep ID 검사 |
| train.py / sweep.py | 서버 단일 실행과 순차 sweep |
| select_run.py / export_model.py | 결과 비교, 설정 선택, 선택한 서버 어댑터 병합 검사 |
| build_colab.py | 모듈, 데이터와 설정을 독립 노트북으로 묶는 생성기 |
| tests/test_runner.py | GPU나 계정 없이 실행 가능한 계약 검사 |
| outputs/ / dist/ / wandb/ | 로컬 실행 결과와 생성 파일. Git 제외 |

## CPU에서 구조 확인

저장소 루트에서 표준 라이브러리만으로 실행한다.

```bash
python -m unittest discover -s tests -v
python build_colab.py --baseline
```

두 번째 명령은 기본 설정으로 dist/baseline.ipynb를 생성한다. 실험 결과를 반영할 때는 선택 후 옵션 없이 실행한다.

## 학습과 평가

주어진 강의 자료와 공개 문항을 기반으로 생성형 AI를 이용해 문답과 구현을 작성했다. 원본 강의 파일이나 게시판 글, 다른 학생의 코드는 포함하지 않았다. 교수자 제공 테스트 템플릿의 다운로드·로딩·생성 절차를 활용했다.

공개 문제는 학습 데이터이므로 완전 일치율은 회상 지표다. 검증 손실은 모범 답안 토큰의 평균 음의 로그우도다. 의미가 같은 다른 답변도 정답일 수 있다. 생성 문장의 사실성, 질문 부합성, 문장 수와 길이를 별도로 점검한다. 검증과 점검 세트에 학습한 개념이 포함되므로 새 개념에 대한 성능으로 해석할 수 없다.
