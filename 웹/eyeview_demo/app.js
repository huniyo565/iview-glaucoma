"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const data = window.EYEVIEW_DATA;
  const ids = ["image", "fusionOriginal", "fusionMean"];
  const names = {
    image: "ROI 영상만",
    fusionOriginal: "ROI 영상 + 첫 방문 시야",
    fusionMean: "세 각도 특징 평균 + 첫 방문 시야",
  };
  const validScore = (value) => Number.isFinite(value) && value >= 0 && value <= 1;
  const failure = $("load-error");

  function validateInput() {
    if (!data || !Array.isArray(data.models) || !Array.isArray(data.cases)
        || !data.cohort || data.threshold !== .5) return false;
    const {cohort, cases, models} = data;
    if (![cohort.subjects, cohort.eyes, cohort.positives, cohort.negatives, cohort.folds]
      .every((count) => Number.isInteger(count) && count > 0)
      || cohort.positives + cohort.negatives !== cohort.eyes) return false;
    return models.length === ids.length && new Set(models.map((model) => model.id)).size === ids.length
      && models.every((model) => ids.includes(model.id) && validScore(model.auroc) && validScore(model.ap)
        && [model.tn, model.fp, model.fn, model.tp].every((count) => Number.isInteger(count) && count >= 0)
        && model.tn + model.fp === cohort.negatives && model.fn + model.tp === cohort.positives)
      && cases.length === 4 && new Set(cases.map((item) => item.id)).size === cases.length
      && cases.every((item) => (item.truth === 0 || item.truth === 1)
        && typeof item.label === "string" && ["좌안", "우안"].includes(item.side) && item.scores
        && (/^assets\/case-[a-d]\.jpg$/.test(item.image) || /^data:image\/jpeg;base64,[A-Za-z0-9+/=]+$/.test(item.image))
        && ids.every((key) => validScore(item.scores[key])));
  }

  if (!validateInput()) {
    failure.hidden = false;
    failure.textContent = "검증 데이터를 읽을 수 없습니다. EyeView_웹데모.html 파일을 다시 열어 주세요.";
    $("cases").hidden = true;
    $("results").hidden = true;
    return;
  }

  const models = new Map(data.models.map((model) => [model.id, model]));
  const finalModel = models.get("fusionMean");
  const state = {caseId: data.cases[0].id, modelId: "fusionMean", metric: "auroc", revealed: false};
  const scoreValue = (p) => p > .999 ? ">0.999" : p < .001 ? "<0.001" : p.toFixed(3);
  const signed = (delta) => (delta < 0 ? "−" : "+") + Math.abs(delta).toFixed(3);
  const label = (progressed) => progressed ? "진행" : "비진행";
  const activeCase = () => data.cases.find((item) => item.id === state.caseId);
  const predicted = (item) => item.scores[state.modelId] >= data.threshold;
  const el = (tag, className, text) => {
    const item = document.createElement(tag);
    if (className) item.className = className;
    if (text !== undefined) item.textContent = text;
    return item;
  };

  const tabElements = new Map();
  for (const item of data.cases) {
    const button = el("button", null, item.label);
    button.type = "button";
    button.addEventListener("click", () => {
      if (state.caseId !== item.id) {
        state.caseId = item.id;
        state.revealed = false;
        renderCase();
      }
    });
    tabElements.set(item.id, button);
    $("case-tabs").append(button);
  }
  const scoreElements = new Map();
  for (const id of ids) {
    const button = el("button", "score-card");
    button.type = "button";
    const number = el("span", "value");
    const track = el("span", "score-track");
    track.setAttribute("aria-hidden", "true");
    const fill = el("span", "score-fill");
    track.append(fill);
    button.append(el("strong", null, names[id]), number, track);
    button.addEventListener("click", () => {
      state.modelId = id;
      renderScores(activeCase());
      renderTruth();
    });
    scoreElements.set(id, {button, number, fill});
    $("score-list").append(button);
  }

  function renderScores(item) {
    for (const [id, {button, number, fill}] of scoreElements) {
      const score = item.scores[id];
      number.textContent = scoreValue(score);
      fill.style.setProperty("--fraction", (score * 100).toFixed(3) + "%");
      button.setAttribute("aria-pressed", String(id === state.modelId));
    }
    const note = $("prediction-note");
    note.replaceChildren(
      document.createTextNode(names[state.modelId] + " · "),
      el("strong", null, label(predicted(item)) + " 예측")
    );
  }

  function renderTruth() {
    const button = $("reveal-button");
    button.textContent = state.revealed ? "추적 결과 가리기" : "추적 결과 보기";
    button.setAttribute("aria-expanded", String(state.revealed));
    $("truth-result").hidden = !state.revealed;
    $("truth-prompt").hidden = state.revealed;
    if (state.revealed) {
      const item = activeCase();
      const progress = Boolean(item.truth);
      const guess = predicted(item);
      const same = progress === guess;
      $("truth-result").dataset.match = String(same);
      $("truth-label").textContent = label(progress);
      let detail;
      if (same) detail = "선택한 모델의 예측과 실제 추적 결과가 일치했습니다.";
      else if (progress) detail = "미검출 사례입니다. 추적 검사에서는 진행이 확인됐습니다.";
      else detail = "오탐 사례입니다. 추적 검사에서는 비진행으로 분류됐습니다.";
      $("truth-explain").textContent = detail;
    }
  }

  function renderCase() {
    const item = activeCase();
    for (const [id, button] of tabElements) {
      button.setAttribute("aria-pressed", String(id === state.caseId));
    }
    $("scan-case").textContent = item.label + " · 시험 그룹 " + (Number(item.fold) + 1);
    $("case-side").textContent = item.side;
    $("case-image").alt = item.label + " " + item.side + "의 첫 방문 안저 ROI";
    $("case-image").src = item.image;
    renderScores(item);
    renderTruth();
  }

  const metricButtons = Array.from(document.querySelectorAll("button[data-metric]"));
  function renderMetrics() {
    for (const tab of metricButtons) tab.setAttribute("aria-pressed", String(tab.dataset.metric === state.metric));
    const chart = $("metric-chart");
    const title = state.metric === "auroc" ? "AUROC" : "평균정밀도";
    chart.setAttribute("aria-label", "모델별 " + title + " · 0부터 1까지");
    chart.replaceChildren(...ids.map((id) => {
      const val = models.get(id)[state.metric];
      const row = el("div", "metric-row" + (id === "fusionMean" ? " is-final" : ""));
      const track = el("span", "metric-track");
      track.setAttribute("aria-hidden", "true");
      const fill = el("span", "metric-fill");
      fill.style.setProperty("--fraction", (val * 100).toFixed(3) + "%");
      track.append(fill);
      row.append(el("strong", null, names[id]), el("span", "metric-number", val.toFixed(3)), track);
      return row;
    }));
    const desc = state.metric === "auroc"
      ? "진행 눈에 더 높은 점수를 주는 정도를 비교합니다."
      : "점수를 내림차순으로 볼 때 진행 눈을 얼마나 잘 찾아내는지 요약합니다.";
    const diff = data.pairedFeatureMeanVsOriginal?.[state.metric];
    const suffix = diff && [diff.delta, diff.low, diff.high].every(Number.isFinite)
      ? " 원본 영상 결합 대비 세 각도 평균의 차이 " + signed(diff.delta) +
        " · 환자 단위 95% 구간 " + signed(diff.low) + "~" + signed(diff.high)
      : "";
    $("metric-description").textContent = desc + suffix;
  }

  $("reveal-button").addEventListener("click", () => {
    state.revealed = !state.revealed;
    renderTruth();
  });
  for (const button of metricButtons) {
    button.addEventListener("click", () => {
      state.metric = button.dataset.metric;
      renderMetrics();
    });
  }

  $("hero-auc").textContent = finalModel.auroc.toFixed(3);
  $("hero-eyes").textContent = data.cohort.eyes;
  $("cohort-line").textContent = data.cohort.subjects + "명 · " + data.cohort.eyes + "안 · 진행 " +
    data.cohort.positives + "안 · 고정 " + data.cohort.folds + "-fold";
  for (const key of ["tp", "fp", "tn", "fn"]) $("cm-" + key).textContent = finalModel[key] + "안";
  renderCase();
  renderMetrics();
})();

(() => {
  const $ = (id) => document.getElementById(id);
  const form = $("upload-form");
  const input = $("upload-file");
  const preview = $("upload-image");
  const runButton = $("upload-run");
  const clearButton = $("upload-clear");
  const retryButton = $("upload-retry");
  const status = $("upload-status");
  const message = $("upload-message");
  const result = $("upload-result");
  const allowedTypes = new Set(["image/jpeg", "image/png", "image/webp"]);
  const maximumBytes = 8 * 1024 * 1024;
  const local = ["http:", "https:"].includes(location.protocol)
    && ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);
  let sourceUrl;
  let selectedFile;
  let activeRequest;
  let selectionVersion = 0;
  let ready = false;
  let statusTimer;

  function setMessage(text, error = false) {
    message.hidden = !text;
    message.textContent = text;
    message.classList.toggle("upload-error", error);
  }

  function updateControls() {
    runButton.disabled = !ready || !selectedFile || Boolean(activeRequest);
    clearButton.disabled = input.files.length === 0;
    runButton.textContent = activeRequest ? "계산 중…" : "진행 점수 계산";
    form.setAttribute("aria-busy", String(Boolean(activeRequest)));
  }

  async function checkStatus() {
    clearTimeout(statusTimer);
    if (!local) {
      status.textContent = "사진 예측은 EyeView_사진예측_시작.cmd로 연 화면에서 실행할 수 있어요.";
      return;
    }
    ready = false;
    retryButton.hidden = true;
    status.textContent = "로컬 모델 연결 확인 중…";
    status.dataset.ready = "false";
    updateControls();
    try {
      const response = await fetch("/api/status", {
        mode: "same-origin", redirect: "error", credentials: "omit", cache: "no-store",
        signal: AbortSignal.timeout(5000),
      });
      if (!response.ok) throw new Error("Model status unavailable");
      const payload = await response.json();
      if (payload.ready === true) {
        ready = true;
        status.textContent = "로컬 모델 연결됨";
        status.dataset.ready = "true";
      } else if (payload.loading === true) {
        status.textContent = "로컬 모델을 불러오는 중이에요. 준비되면 계산 버튼을 사용할 수 있어요.";
        statusTimer = setTimeout(checkStatus, 2500);
      } else {
        status.textContent = typeof payload.error === "string" ? payload.error : "로컬 모델을 사용할 수 없어요.";
        retryButton.hidden = false;
      }
    } catch {
      status.textContent = "로컬 모델에 연결할 수 없어요. EyeView_사진예측_시작.cmd로 연 화면인지 확인해 주세요.";
      status.dataset.ready = "false";
      retryButton.hidden = false;
    }
    updateControls();
  }

  function resetPhoto() {
    selectionVersion += 1;
    if (activeRequest) activeRequest.abort();
    activeRequest = undefined;
    selectedFile = undefined;
    if (sourceUrl) URL.revokeObjectURL(sourceUrl);
    sourceUrl = undefined;
    preview.removeAttribute("src");
    preview.hidden = true;
    $("upload-placeholder").hidden = false;
    result.hidden = true;
    setMessage("");
    updateControls();
  }

  input.addEventListener("change", async () => {
    resetPhoto();
    const file = input.files[0];
    if (!file) return;
    if (!allowedTypes.has(file.type)) {
      setMessage("JPG, PNG 또는 WebP 사진을 선택해 주세요.", true);
      return;
    }
    if (file.size === 0 || file.size > maximumBytes) {
      setMessage("내용이 있는 8 MB 이하의 사진을 선택해 주세요.", true);
      return;
    }
    const version = selectionVersion;
    sourceUrl = URL.createObjectURL(file);
    preview.src = sourceUrl;
    try {
      await preview.decode();
      if (version !== selectionVersion) return;
      selectedFile = file;
      preview.hidden = false;
      $("upload-placeholder").hidden = true;
      updateControls();
    } catch {
      if (version !== selectionVersion) return;
      resetPhoto();
      setMessage("사진을 읽을 수 없어요. 다른 파일을 선택해 주세요.", true);
    }
  });

  clearButton.addEventListener("click", () => {
    input.value = "";
    resetPhoto();
    input.focus();
  });
  retryButton.addEventListener("click", checkStatus);

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!local || !ready || !selectedFile || activeRequest) return;
    const request = new AbortController();
    activeRequest = request;
    result.hidden = true;
    setMessage("선택한 ROI의 영상 특징과 진행 점수를 계산하는 중이에요.");
    updateControls();
    try {
      const response = await fetch("/api/predict", {
        method: "POST", body: selectedFile, headers: {"Content-Type": selectedFile.type},
        mode: "same-origin", redirect: "error", credentials: "omit", cache: "no-store", signal: request.signal,
      });
      const payload = await response.json();
      if (request.signal.aborted) return;
      if (!response.ok) {
        setMessage(typeof payload.error === "string" ? payload.error : "사진을 처리할 수 없어요.", true);
        return;
      }
      const {score, threshold, model_name, training_scope} = payload;
      if (!Number.isFinite(score) || score < 0 || score > 1 || threshold !== .5) {
        setMessage("서버에서 유효한 모델 점수를 받지 못했어요.", true);
        return;
      }
      const rounded = score.toFixed(3);
      $("upload-score").textContent = rounded === "0.500" && score < threshold ? "<0.500" : rounded;
      $("upload-label").textContent = (score >= threshold ? "진행 예측" : "비진행 예측") + " · 기준 0.5";
      $("upload-bar").style.setProperty("--fraction", (score * 100) + "%");
      $("upload-model").textContent = [model_name, training_scope]
        .filter((item) => typeof item === "string" && item.trim()).join(" · ");
      setMessage("");
      result.hidden = false;
    } catch {
      if (!request.signal.aborted) setMessage("점수를 받지 못했어요. 로컬 서버를 확인하고 다시 시도해 주세요.", true);
    } finally {
      if (activeRequest === request) {
        activeRequest = undefined;
        updateControls();
      }
    }
  });

  checkStatus();
})();

