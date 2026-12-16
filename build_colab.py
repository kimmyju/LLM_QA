"""Bundle the current shared source, data and selected schedule into one offline-source notebook."""
import argparse
import json
from pathlib import Path
import pprint

from qa.data import fingerprint, load_data, validate
from qa.tracking import ROOT


def module(name):
    lines = (ROOT / "qa" / (name + ".py")).read_text(encoding="utf8").splitlines()
    return "\n".join(line for line in lines if not line.startswith("from qa."))


def notebook(parts):
    cells = []
    for i, (kind, text) in enumerate(parts):
        c = dict(id=f"qa-{i}", cell_type=kind, metadata={}, source=text.strip().splitlines(True))
        if kind == "code":
            compile(text, f"cell-{i}", "exec")
            c.update(execution_count=None, outputs=[])
        cells.append(c)
    return dict(nbformat=4, nbformat_minor=5, cells=cells, metadata=dict(
        accelerator="GPU", kernelspec=dict(name="python3", display_name="Python 3", language="python")))


def build(config, data, label):
    validate(config)
    req = (ROOT / "requirements-colab.txt").read_text().splitlines()
    setup = """import os, sys, subprocess
os.environ.update(USE_TF='0', USE_FLAX='0', TOKENIZERS_PARALLELISM='false')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *PACKAGES], check=True)"""
    md, code = "markdown", "code"
    public = [r["question"] for r in data["train"] if r["public"]]
    test = notebook([
        (md, "# 자연어처리 QA 테스트\nColab GPU에서 QUESTIONS를 교체한 후 순서대로 실행한다."),
        (code, setup.replace("PACKAGES", repr([x for x in req if not x.startswith("peft")]))),
        (code, 'MODEL_ZIP_URL = ""'),
        (code, module("model_io") + "\nfolder = prepare_model_dir(MODEL_ZIP_URL, Path('/content/qwen25_cache'))\nmodel, tokenizer = load_model(folder)"),
        (code, "QUESTIONS = " + pprint.pformat(public)),
        (code, module("inference")),
        (code, "answers = answer_questions(model, tokenizer, QUESTIONS)"),
    ])
    writer = '''MODEL_ZIP_URL = ""  # ZIP 공유 후 입력하고 이 셀만 다시 실행
if MODEL_ZIP_URL.strip():
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        remote = Path(tmp) / "file.zip"
        download_zip(MODEL_ZIP_URL.strip(), remote)
        if digest(remote) != digest(archive):
            raise ValueError("공유 ZIP과 이 실행의 모델이 다릅니다.")
    spec = TEST_SPEC
    spec["cells"][2]["source"] = ["MODEL_ZIP_URL = " + repr(MODEL_ZIP_URL.strip())]
    (out / "test.ipynb").write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf8")
    print(out / "test.ipynb", out / "train.jsonl")
else:
    print("공유 URL 입력 전입니다. ZIP을 올리고 이 셀만 다시 실행하세요.")'''
    return notebook([
        (md, f"""# 자연어처리 기말 · Qwen2.5-1.5B-Instruct
설정 출처는 {label}이다. Colab T4 새 런타임에서 순서대로 실행한다. 코드와 문답을 포함하므로 저장소와 W&B 계정은 필요 없다. 기본 모델과 패키지는 인터넷에서 받는다.

공개 문제와 수업 자료 기반 문답을 사용했다. 생성형 AI로 문답과 코드를 작성하고 교수자 테스트 템플릿의 로더를 사용했다. 공개 10문항은 학습에 포함한다. 검증 24문항의 응답 토큰 평균 손실로 최적 에폭을 선택한다. 별도 점검 10문항은 모델 선택에 사용하지 않는다."""),
        (code, setup.replace("PACKAGES", repr(req))),
        (md, "## 공통 모듈과 실행 설정"),
        *[(code, module(n)) for n in ("data", "inference", "model_io", "engine", "export")],
        (code, "config = " + pprint.pformat(config) + """
out = Path(tempfile.mkdtemp(prefix="course_", dir="/content"))
print(out, config, torch.__version__)"""),
        (md, "## 문답과 데이터 검증\n원문과 질문 변형은 각각 하나의 행이다. 학습용 JSONL의 copies는 에폭당 노출 횟수다."),
        (code, "records = " + pprint.pformat(data, width=125, sort_dicts=False) + """
for name, rows in records.items():
    (out / (name + '.jsonl')).write_text(''.join(json.dumps(r, ensure_ascii=False)+'\\n' for r in rows), encoding='utf8')
data = load_data(out)
print({k: len(v) for k,v in data.items()}, fingerprint(data))
if fingerprint(data) != """ + repr(fingerprint(data)) + ": raise ValueError('데이터 불일치')"),
        (md, "## 학습과 검증\n프롬프트와 패딩을 손실에서 제외한다. 응답과 종료 토큰을 학습하며 원래 학습 스케줄 전체를 실행한다."),
        (code, "metrics = fit(config, data, out, before=True)\nprint(metrics)"),
        (md, "## 병합 모델 재로딩 및 답변 검토"),
        (code, """archive = export_and_test(config, data, out)
prior = json.loads((out / 'before.json').read_text(encoding='utf8'))
final = json.loads((out / 'final.json').read_text(encoding='utf8'))
for a,b in zip(prior, final[-len(prior):]):
    print(a['question'], '학습 전', a['raw'], '학습 후', b['prediction'], sep='\\n')
print(out, '에서 ZIP과 train.jsonl을 확인하세요.')"""),
        (md, """## 제출 파일 준비
출력 폴더의 qwen25_sft_model.zip을 공유 저장소에 올리고 로그인 없이 다운로드할 수 있게 설정한다. 주소를 아래에 넣고 이 셀을 실행한다. ZIP의 SHA256이 같을 때만 test.ipynb를 생성한다. 새 런타임에서 테스트를 확인한다. 실행 출력이 포함된 현재 노트북과 test.ipynb 및 train.jsonl을 제출한다."""),
        (code, writer.replace("TEST_SPEC", pprint.pformat(test, width=110).replace("\n", "\n    "))),
    ])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", action="store_true", help="Explicitly build defaults before selection")
    args = p.parse_args()
    data = load_data(ROOT / "data")
    if args.baseline:
        config, label = json.loads((ROOT / "configs/base.json").read_text()), "기본값"
    else:
        choice = json.loads((ROOT / "outputs/selected.json").read_text())
        if choice["result"]["data_sha"] != fingerprint(data):
            raise SystemExit("Training data changed")
        config, label = choice["config"], "서버에서 선택한 설정"
    dest = ROOT / "dist" / ("baseline.ipynb" if args.baseline else "train.ipynb")
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(build(config, data, label), ensure_ascii=False, indent=1), encoding="utf8")
    print(dest)


if __name__ == "__main__":
    main()
