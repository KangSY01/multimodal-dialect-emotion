// 데모 페이지: 예시/업로드 → POST /predict → audio_only vs attention 비교 표시
const KO = { angry: '화남', disgust: '혐오', fear: '두려움', happiness: '기쁨', neutral: '중립', sadness: '슬픔', surprise: '놀람' };
const F0_KNOTS = [2.68, 10.08, 13.38, 17.29, 32.23]; // 평가셋 F0 범위(반음): 최소, 사분위 경계 3개, 최대
const STEPS = ['stt', 'feat', 'clf'];
const STEP_NAME = { stt: '음성 인식', feat: '특징 추출', clf: '감정 분류' };

const $ = id => document.getElementById(id);
const ko = l => KO[l] || l;
const pct = p => Math.round(p * 100);
const top1 = probs => Object.keys(probs).reduce((a, b) => (probs[b] > probs[a] ? b : a));

let source = null; // {blob, name}
let objUrl = null;
let busy = false;

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}

function status(msg, isErr) {
  $('status').textContent = msg;
  $('status').className = 'status' + (isErr ? ' err' : '');
}

// ---------- 입력 ----------
async function loadExamples() {
  const box = $('examples');
  try {
    const names = await (await fetch('/examples')).json();
    if (!names.length) {
      box.replaceChildren(el('p', 'muted', 'serving/examples/에 wav를 넣으면 여기에 버튼이 생겨요'));
      return;
    }
    box.replaceChildren(...names.map(name => {
      const b = el('button', 'ex', name.replace(/\.wav$/i, '').replace(/_/g, ' '));
      b.type = 'button';
      b.setAttribute('aria-pressed', 'false');
      b.onclick = () => pickExample(name, b);
      return b;
    }));
  } catch {
    box.replaceChildren(el('p', 'status err', '예시 목록을 불러오지 못했어요'));
  }
}

function press(btn) {
  document.querySelectorAll('.ex').forEach(b => b.setAttribute('aria-pressed', String(b === btn)));
}

async function pickExample(name, btn) {
  if (busy) return;
  press(btn);
  try {
    const r = await fetch('/examples/' + encodeURIComponent(name));
    if (!r.ok) throw new Error(r.status);
    setSource(await r.blob(), name, btn.textContent);
  } catch {
    status('예시 음성을 불러오지 못했어요', true);
  }
}

function pickFile(file) {
  if (!file || busy) return;
  press(null);
  setSource(file, file.name, file.name);
}

function setSource(blob, name, label) {
  source = { blob, name };
  $('source').textContent = label;
  if (objUrl) URL.revokeObjectURL(objUrl);
  objUrl = URL.createObjectURL(blob);
  $('player').src = objUrl;
  $('player').play().catch(() => {}); // 듣는 동안 분석
  $('run').disabled = false;
  analyze();
}

$('file').onchange = e => pickFile(e.target.files[0]);
$('run').onclick = () => analyze();
const drop = $('drop');
['dragenter', 'dragover'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(t => drop.addEventListener(t, () => drop.classList.remove('over')));
drop.addEventListener('drop', e => { e.preventDefault(); pickFile(e.dataTransfer.files[0]); });
// 영역 밖에 떨어뜨려도 브라우저가 파일을 열어 버리지 않게
['dragover', 'drop'].forEach(t => window.addEventListener(t, e => e.preventDefault()));

// ---------- 처리 단계 ----------
// API는 한 번의 호출이라 진행 중 단계는 시간으로 어림하고, 끝나면 실제 소요 시간으로 바꾼다
function markStep(i, skipStt) {
  STEPS.forEach((s, j) => {
    const li = document.querySelector(`[data-step="${s}"]`);
    li.dataset.state = s === 'stt' && skipStt ? 'done' : j < i ? 'done' : j === i ? 'active' : '';
    li.querySelector('.t').textContent = s === 'stt' && skipStt ? '건너뜀' : '';
  });
  $('busyMsg').textContent = `${i + 1}/3  ${STEP_NAME[STEPS[i]]} 중…`;
}

function finishSteps(t, skipStt) {
  const sec = { stt: t.stt, feat: t.f0 + t.embed, clf: t.classify };
  STEPS.forEach(s => {
    const li = document.querySelector(`[data-step="${s}"]`);
    li.dataset.state = 'done';
    li.querySelector('.t').textContent = s === 'stt' && skipStt ? '건너뜀'
      : sec[s] < 0.1 ? '0.1초 미만' : sec[s].toFixed(1) + '초';
  });
}

function resetSteps() {
  document.querySelectorAll('.steps li').forEach(li => { li.dataset.state = ''; li.querySelector('.t').textContent = ''; });
}

function setBusy(on) {
  busy = on;
  $('stage').classList.toggle('busy', on);
  $('busyMsg').hidden = !on;
  document.querySelectorAll('.ex, #run, #file').forEach(b => { b.disabled = on; });
}

async function analyze() {
  if (!source || busy) return;
  const text = $('text').value.trim();
  const fd = new FormData();
  fd.append('audio', source.blob, source.name);
  if (text) fd.append('text', text);

  setBusy(true);
  status('');
  const first = text ? 1 : 0;
  markStep(first, !!text);
  const timers = [2500, 5000].slice(first).map((ms, k) => setTimeout(() => markStep(first + k + 1, !!text), ms));
  try {
    const r = await fetch('/predict', { method: 'POST', body: fd });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(typeof d.detail === 'string' ? d.detail : `서버 오류 ${r.status}`);
    timers.forEach(clearTimeout);
    finishSteps(d.timing_sec, !!text);
    render(d);
  } catch (e) {
    timers.forEach(clearTimeout);
    resetSteps();
    status('분석하지 못했어요: ' + e.message, true);
  } finally {
    setBusy(false);
  }
}

// ---------- 결과 ----------
function animate(node, prop, value) {
  node.style.transition = 'none';
  node.style[prop] = '0%';
  void node.offsetWidth; // 0에서 다시 시작
  node.style.transition = '';
  requestAnimationFrame(() => { node.style[prop] = value; });
}

// 감정마다 한 줄: [음성만 막대(왼쪽으로)] [값] [감정] [값] [말 내용까지 막대(오른쪽으로)]
function renderFly(A, M) {
  const bestA = top1(A), bestM = top1(M), fills = [];
  const track = (p, side, best) => {
    const tr = el('span', 'tr tr-' + side), fill = el('span', 'fill' + (best ? ' best' : ''));
    tr.append(fill);
    fills.push([fill, p]);
    return tr;
  };
  const val = (p, side, best) => el('span', `v v-${side}` + (best ? ' best' : ''), pct(p) + '%');
  $('fly').replaceChildren(...Object.keys(A).map(l => {
    const li = el('li', l === 'angry' ? 'angry' : '');
    li.append(track(A[l], 'a', l === bestA), val(A[l], 'a', l === bestA), el('span', 'lab', ko(l)),
              val(M[l], 'm', l === bestM), track(M[l], 'm', l === bestM));
    return li;
  }));
  fills.forEach(([f, p]) => animate(f, 'width', (100 * p).toFixed(1) + '%'));
}

// F0 범위 → 평가셋 안에서의 백분위 (경계 사이는 선형 보간)
function f0Percentile(v) {
  const k = F0_KNOTS;
  if (v <= k[0]) return 0;
  if (v >= k[4]) return 100;
  const i = k.findIndex((x, j) => v < k[j + 1]);
  return 25 * (i + (v - k[i]) / (k[i + 1] - k[i]));
}

function renderF0(v) {
  $('gauge').hidden = v == null;
  if (v == null) {
    $('f0Text').textContent = '억양 변화폭: 측정할 수 없어요 (유성음 없음)';
    return;
  }
  const p = f0Percentile(v);
  const upper = Math.min(100, Math.max(1, Math.round(100 - p)));
  const kind = p >= 75 ? '센 편' : p < 25 ? '약한 편' : '보통';
  $('f0Text').replaceChildren('억양 변화폭: ', el('b', '', `상위 ${upper}%`), ` (${kind})`);
  $('gVal').textContent = v.toFixed(1) + '반음';
  $('gMark').style.setProperty('--tx', p < 12 ? '-10%' : p > 88 ? '-90%' : '-50%');
  animate($('gMark'), 'left', p.toFixed(1) + '%');
}

function renderWeights(w) {
  const a = pct(w.audio), t = 100 - a;
  $('wText').replaceChildren('이 판단에서 모델은 ', el('b', '', `말 내용을 ${t}%`), ' 참고했어요');
  $('wAv').textContent = a + '%';
  $('wTv').textContent = t + '%';
  animate($('wA'), 'width', a + '%');
  animate($('wT'), 'width', t + '%');
}

function setTop(id, probs) {
  const l = top1(probs);
  $(id).textContent = `${ko(l)} ${pct(probs[l])}%`;
  $(id).classList.toggle('angry', l === 'angry');
}

function render(d) {
  const A = d.audio_only.probs, M = d.attention.probs;
  $('intro').hidden = true;
  $('result').hidden = false;

  setTop('topA', A);
  setTop('topM', M);
  // 음성만 화남인데 멀티모달은 아닐 때, 멀티모달의 화남 확률을 함께 보여 준다
  const showAngry = top1(A) === 'angry' && top1(M) !== 'angry';
  $('hlNote').textContent = showAngry ? `(화남 ${pct(M.angry)}%)` : '';

  renderFly(A, M);

  $('saidK').textContent = d.stt_text == null ? '입력한 문장' : '인식된 문장';
  $('said').textContent = d.used_text ? `“${d.used_text}”` : '(알아들은 말이 없어요)';
  renderF0(d.f0_range_st);
  renderWeights(d.attention.modal_weights);
}

loadExamples();
