# LM/LLM Pipeline Plan (정리 및 실행 체크리스트)

작성일: 2025-10-20
작성자: assistant (요약본 — 사용자가 나중에 실행할 수 있도록 정리)

이 문서는 지금까지 대화에서 정리한 LM + LLM 기반 디코딩·후처리 파이프라인 전체를 한곳에 모아 둔 요약입니다.
데이터가 준비되면 이 문서를 기준으로 순서대로 실행하시면 됩니다.

---

## 목적
- 새로 수집한 도메인 텍스트(9k ~ 100k 문장)를 이용해 KenLM(n-gram) 학습 → pyctcdecode(beam + KenLM)로 디코딩 성능 개선.
- 필요시 n-best 후보를 만들어 로컬 LLM으로 재스코어링(rescoring) 또는 문장 후처리(polite polishing) 적용.
- LLM은 우선 후처리(재스코어링) 용도로 사용(안전성 우선). 이후 도메인 적응(LoRA 등)을 통해 성능 개선 가능.

---

## 핵심 체크리스트 (우선순위)
1. 데이터 준비
   - 새로 모은 스크립트(학습/검증/테스트와 겹치지 않는 것) 수집 완료.
   - 포맷/전처리 규칙이 기존 데이터와 동일한지 확인(토큰 단위: jamo/char/syllable/word).
2. Corpus 생성
   - `export_corpus_unit.py` (또는 제공된 스크립트)로 corpus.txt 생성.
   - 권장: train+dev 합쳐 corpus 생성, dev 일부(예: 5%) 따로 보관해 LM 하이퍼파라미터 튜닝용으로 사용.
3. KenLM 학습
   - lmplz 사용: `lmplz -o 3 < corpus.txt > lm.arpa`
   - (옵션) 바이너리 변환: `build_binary lm.arpa lm.bin`
4. Beam + KenLM 디코딩 테스트
   - `decode_with_pyctcdecode_run.py`로 모델 logits에 대해 beam(예: beam_width=100) + kenlm(alpha,beta) 적용.
   - dev에서 beam_width/beam_alpha/beam_beta 그리드 탐색으로 최적 파라미터 찾기.
5. n-best 생성
   - top-K (K=10~50) n-best 저장 (decode 스크립트의 topk 옵션).
6. LLM 준비(선택/후속)
   - 경량 LLM으로 PoC: GPT-J-6B, Llama2-7B(또는 로컬 양자화 모델) 권장.
   - 도메인 적응(선택): LoRA로 continued pretraining 또는 supervised fine-tune(ASR candidate → reference).
7. n-best → LLM 재스코어링(권장 첫 단계)
   - n-best 후보별 LLM log-prob 계산 → combined score = acoustic + α * kenlm + β * llm → 최종 선택.
   - α, β는 dev에서 튜닝.
8. (선택) LLM 기반 문장 교정
   - 보수적 프롬프트(숫자/이름 보존 등) 사용. hallucination 주의.
9. 검증 및 기록
   - dev에서 성능(Mean/Std) 확인, 최종은 test에서 평가. 모든 실험 결과 JSON으로 저장.

---

## 권장 파라미터(출발점)
- KenLM: 3-gram (시작)
- pyctcdecode: beam_width = 50 ~ 100, beam_alpha = 0.5 ~ 0.8, beam_beta = 0.5 ~ 1.0
- n-best K: 20 (LLM 재스코어링 시)
- LLM rescoring weights: α(kenlm)와 β(llm)은 dev에서 그리드 탐색 후 결정

---

## 실행 커맨드 예시 (요약)
1) corpus 추출
```bash
python export_corpus_unit.py \
  --dataset_path /workspace/data/new_scripts_dataset \
  --processor_dir /workspace/code/results_0526_attention_test/transformer_l2_last_resTrue/final_model \
  --splits train \
  --unit jamo \
  --output /workspace/data/lm_corpus/corpus_jamo.txt \
  --dedup
```

2) KenLM 학습 (3-gram)
```bash
lmplz -o 3 < /workspace/data/lm_corpus/corpus_jamo.txt > /workspace/data/lm_corpus/lm_jamo_3gram.arpa
build_binary /workspace/data/lm_corpus/lm_jamo_3gram.arpa /workspace/data/lm_corpus/lm_jamo_3gram.bin
```

3) Beam + KenLM 디코딩 예시
```bash
python decode_with_pyctcdecode_run.py \
  --model_dir /workspace/code/results_0526_attention_test/transformer_l2_last_resTrue/final_model \
  --dataset_path /workspace/data/dysarthria_preprocessed_0228/dataset \
  --kenlm /workspace/data/lm_corpus/lm_jamo_3gram.arpa \
  --batch_size 8 \
  --beam_width 100 \
  --beam_alpha 0.6 \
  --beam_beta 1.0 \
  --split test \
  --topk 20 \
  --output /workspace/data/lm_corpus/decode_results_beam100_alpha0.6_beta1.0_top20.json
```

4) n-best → LLM 재스코어링 (개념)
- pyctcdecode로 얻은 n-best 목록을 LLM에 배치로 넣어 log-prob를 계산하고 combined score로 선택.

---

## 파일 / 스크립트 (참조)
- export_corpus_unit.py — corpus 추출 스크립트 (unit 옵션: jamo/char/word)
- decode_with_pyctcdecode_run.py — pyctcdecode + KenLM 디코딩 & n-best 저장
- run_seeds.py — (옵션) 재현성 시드 반복 실행용 래퍼
- (추후) lora_finetune_llm.py — LLM 도메인 적응(LoRA) 스크립트 (원하면 생성)
- (추후) nbest_rescore_with_llm.py — n-best -> LLM rescoring 스크립트

---

## 주의사항 / 팁
- 반드시 LM 코퍼스의 토큰 단위가 모델이 쓰는 토큰 단위와 일치해야 합니다.
- corpus는 train/dev/test와 절대 겹치지 않도록 주의하세요(정보 누수).
- LLM 재스코어링은 비용이 크므로 처음엔 작은 샘플로 PoC 진행.
- FP16 / 양자화 / LoRA를 이용하면 LLM 비용을 크게 줄일 수 있음.

---

## 다음 단계(사용자가 실행 가능한 액션)
- 데이터 수집이 끝나면 `export_corpus_unit.py`로 corpus 생성 후 KenLM 학습 → decode 스크립트 실행.
- 원하시면 제가 (A) corpus 추출 스크립트를 귀하 환경에 맞게 고정해드리거나,
  (B) KenLM 학습 및 decode 파이프라인을 자동으로 실행하는 배치 스크립트를 만들어 드리겠습니다.
  또는 (C) LLM LoRA 적응 및 n-best rescoring 스크립트를 먼저 준비해 드릴 수 있습니다.

---

끝.