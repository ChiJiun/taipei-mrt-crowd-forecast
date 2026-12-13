#!/usr/bin/env bash
# 在 Google Colab（google-colab-cli）上執行 README「重現主結果」三支程式，
# 下載 results/、figures/ 與迴歸模型（data/interim/reg_models/）回本機。
#
# 用法（在 repo 根目錄）：
#   bash colab/run_colab.sh            # 結果只放到 colab_runs/<時間戳>/
#   APPLY=1 bash colab/run_colab.sh    # 另外把 results/、figures/ 覆寫回 repo
#   DRIVE=1 bash colab/run_colab.sh    # 另外備份到 MyDrive/Colab-AI/outputs/taipei-mrt-crowd-forecast/
#                                      # （需在互動終端機執行：開機後會先印出 Drive 授權連結並等待按 Enter）
#   QUICK=1 bash colab/run_colab.sh    # 43_alert_backtest.py 加 --quick（只跑 2026-09 主切分，較快）
#   STEPS="43" bash colab/run_colab.sh # 只跑指定步驟（20、42、43、tune，以空白分隔），預設 20 42 43
#   STEPS="tune" bash colab/run_colab.sh   # LightGBM-B 超參數搜尋（src/20_tune.py，背景執行並定期輪詢）
#     TUNE_ARGS="--trials 30 --timeout-min 60"（傳給 20_tune.py）、TUNE_MAX_HOURS=6（輪詢上限）
#
# 注意：--quick 產生的 clf_backtest*.csv 只有 2026-09，會蓋掉 repo 內的多月回測結果，
#       因此 QUICK=1 時不允許 APPLY=1。
#
# 需求：已安裝並登入 colab CLI（colab usage 不需重新授權）。
set -euo pipefail
export COLUMNS=${COLUMNS:-200}

ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"

# 0.8.1 起 colab exec 才會把遠端例外／SystemExit 轉成非 0 結束碼（--timeout 0 不限時需 0.7.6+）
CLI_VER=$(colab version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1 || true)
if [[ -z "$CLI_VER" || "$(printf '%s\n' 0.8.1 "$CLI_VER" | sort -V | head -1)" != "0.8.1" ]]; then
  echo "[colab_run] 需要 google-colab-cli >= 0.8.1（目前：${CLI_VER:-未知}），請先 uv tool upgrade google-colab-cli" >&2
  exit 2
fi
if [[ "${APPLY:-0}" == "1" && -n "$(git status --porcelain -- results figures)" ]]; then
  echo "[colab_run] results/ 或 figures/ 有未 commit 的變更，APPLY=1 覆寫後將無法用 git 還原，請先處理" >&2
  exit 2
fi

TS=$(date +%Y%m%d-%H%M%S)
REV=$(git rev-parse --short HEAD)
# 打包的是工作目錄；有未 commit 的程式或資料變更時，模型檔名標記 -dirty
if [[ -n "$(git status --porcelain -- src data requirements.txt colab)" ]]; then REV="$REV-dirty"; fi
OUT="$ROOT/colab_runs/$TS"
S="mrt-$TS"
WORK=$(mktemp -d)
mkdir -p "$OUT"

cleanup() {
  # 不論成功或失敗都釋放 Colab VM，避免持續扣 compute units
  if [[ "${SESSION_STARTED:-0}" == "1" ]]; then
    if colab stop -s "$S" >/dev/null 2>&1; then
      echo "[colab_run] session $S 已釋放"
    else
      echo "[colab_run] 警告：colab stop -s $S 失敗，VM 可能仍在計費，請用 colab sessions 確認並手動停止" >&2
    fi
  fi
  rm -rf "$WORK"
}
trap cleanup EXIT

if [[ "${QUICK:-0}" == "1" && "${APPLY:-0}" == "1" ]]; then
  echo "[colab_run] QUICK=1 會缺少多月回測結果，不能與 APPLY=1 同時使用" >&2
  exit 2
fi
STEPS=${STEPS:-"20 42 43"}
QUICK_FLAG=""
if [[ "${QUICK:-0}" == "1" ]]; then QUICK_FLAG=" --quick"; fi
echo "[colab_run] commit=$REV steps=$STEPS out=$OUT"
tar czf "$WORK/bundle.tgz" requirements.txt colab/constraints.txt src/*.py \
  data/processed data/external results/cluster_assignments.csv

SESSION_STARTED=1
colab new -s "$S" --high-mem || colab new -s "$S"
colab upload -s "$S" "$WORK/bundle.tgz" /content/bundle.tgz

# Drive 授權需要人在瀏覽器同意並按 Enter，所以只在互動終端機、且在訓練前先掛載
DRIVE_OK=0
if [[ "${DRIVE:-0}" == "1" ]]; then
  if [[ -t 0 ]] && colab drivemount -s "$S"; then
    DRIVE_OK=1
  else
    echo "[colab_run] 警告：非互動終端機或 drivemount 失敗，略過 Drive 備份"
  fi
fi

cat > "$WORK/step.py" <<'PY'
import os, subprocess, sys, time
cmd = os.environ["STEP_CMD"]
os.makedirs("/content/proj", exist_ok=True)
t = time.time()
p = subprocess.Popen(cmd, shell=True, cwd="/content/proj", stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True)
missing_glyph = 0
for line in p.stdout:
    if "missing from font" in line:
        missing_glyph += 1
        continue
    if "fig.savefig" in line:
        continue
    print(line, end="", flush=True)
p.wait()
if missing_glyph:
    print(f"[warn] {missing_glyph} 筆 matplotlib 缺字警告（中文字型可能未生效）", flush=True)
print(f"[exit={p.returncode} elapsed={time.time() - t:.0f}s] {cmd}", flush=True)
if p.returncode:
    raise SystemExit(p.returncode)
print("__COLAB_STEP_OK__", flush=True)
PY

# 除了 colab exec 的結束碼，也要求輸出出現成功標記，才算該步驟成功
run() {
  local t=${2:-0}
  # colab exec 在連線中斷（Connection was lost）後可能不會結束，有時限的步驟再用 timeout 包一層
  if (( t > 0 )) && command -v timeout >/dev/null; then
    timeout -k 30 $((t + 120)) colab exec -s "$S" -f "$WORK/step.py" --timeout "$t" --env "STEP_CMD=$1"
  else
    colab exec -s "$S" -f "$WORK/step.py" --timeout "$t" --env "STEP_CMD=$1"
  fi | tee "$WORK/step.log"
  if ! grep -q "__COLAB_STEP_OK__" "$WORK/step.log"; then
    echo "[colab_run] 步驟失敗：$1" >&2
    return 1
  fi
}

# 解壓、安裝中文字型（圖表標籤用）與固定版本套件
run "mkdir -p /content/proj && cd /content/proj && tar xzf /content/bundle.tgz && mkdir -p results figures" 300
run "apt-get -qq update >/dev/null && apt-get -qq install -y fonts-noto-cjk >/dev/null && rm -rf ~/.cache/matplotlib && fc-list | grep -c 'Noto Sans CJK'" 900
run "python --version && pip install -q -r requirements.txt -c colab/constraints.txt && pip list 2>/dev/null | grep -iE '^(pandas|numpy|lightgbm|scikit-learn|pyarrow|matplotlib) '" 900

for step in $STEPS; do
  case "$step" in
    20) run "python -u src/20_regression.py" ;;
    42) run "python -u src/42_crowd_main.py" ;;
    43) run "python -u src/43_alert_backtest.py${QUICK_FLAG}" ;;
    tune)
      # 搜尋需數小時，單一 colab exec 連線不保證撐得住，所以在遠端背景執行並每 5 分鐘輪詢
      run "pip install -q optuna -c colab/constraints.txt && rm -f tune.log tune.exit && (setsid nohup bash -c 'python -u src/20_tune.py ${TUNE_ARGS:---trials 30 --timeout-min 60} > tune.log 2>&1; echo \$? > tune.exit' </dev/null >/dev/null 2>&1 &) && echo started" 600
      polls=$(( ${TUNE_MAX_HOURS:-6} * 12 ))
      done_ok=0
      for ((i = 1; i <= polls; i++)); do
        sleep 300
        if run "tail -n 2 tune.log; test -f tune.exit" 120; then done_ok=1; break; fi
      done
      if [[ "$done_ok" != "1" ]]; then
        echo "[colab_run] 調參超過 ${TUNE_MAX_HOURS:-6} 小時仍未結束，停止" >&2
        exit 1
      fi
      run "tail -n 25 tune.log; exit \$(cat tune.exit)" 120
      ;;
    *) echo "[colab_run] 未知步驟：$step" >&2; exit 2 ;;
  esac
done

run "mkdir -p data/interim/reg_models data/interim/reg_models_tuned && tar czf /content/out.tgz results figures data/interim/reg_models data/interim/reg_models_tuned && ls -la /content/out.tgz" 600
if [[ "$DRIVE_OK" == "1" ]]; then
  run "d=/content/drive/MyDrive/Colab-AI/outputs/taipei-mrt-crowd-forecast/$TS-$REV && mkdir -p \$d && cp /content/out.tgz \$d/ && ls -la \$d" 600 \
    || echo "[colab_run] 警告：Drive 備份失敗，繼續下載"
fi
colab download -s "$S" /content/out.tgz "$OUT/out.tgz"

tar xzf "$OUT/out.tgz" -C "$OUT"
echo "$REV" > "$OUT/COMMIT"
mkdir -p "$OUT/models"
for d in reg_models reg_models_tuned; do
  mv "$OUT/data/interim/$d" "$OUT/models/$d"
  if [[ -n "$(ls -A "$OUT/models/$d")" ]]; then
    tar czf "$OUT/$d-$REV.tgz" -C "$OUT/models" "$d"
    echo "[colab_run] 模型：$(ls "$OUT/models/$d" | wc -l) 個檔案 -> $OUT/$d-$REV.tgz"
  fi
done
rm -rf "$OUT/data"

if [[ "${APPLY:-0}" == "1" ]]; then
  cp -r "$OUT/results/." results/
  cp -r "$OUT/figures/." figures/
  echo "[colab_run] 已覆寫 results/、figures/"
fi
echo "[colab_run] DONE $OUT"
