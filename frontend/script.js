"use strict";
const $ = id => document.getElementById(id);
let current = null, previewURL = "", revision = 0, online = false;

function drawRows(top = []) {
  const rows = [0, 1, 2].map(i => {
    const item = top[i];
    const row = document.createElement("li");
    const text = document.createElement("span");
    const value = document.createElement("span");
    const track = document.createElement("div");
    track.className = "track";
    text.textContent = (i + 1) + "　" + (item ? item.name : "待识别");
    value.textContent = item ? (item.score * 100).toFixed(2) + "%" : "—";
    const bar = document.createElement("i");
    bar.style.width = (item ? item.score * 100 : 0) + "%";
    track.append(bar);
    row.append(text, value, track);
    return row;
  });
  $("rank").replaceChildren(...rows);
}

function showError(message = "") {
  $("error").hidden = !message;
  $("error").textContent = message;
}

function reset() {
  revision++;
  current = null;
  if (previewURL) URL.revokeObjectURL(previewURL);
  $("preview").hidden = true;
  $("preview").removeAttribute("src");
  $("empty").hidden = false;
  $("filename").textContent = "尚未选择图片";
  $("size").textContent = "JPG、PNG、WebP，最大 10 MB";
  $("dimensions").textContent = "";
  $("winner").textContent = "等待选图";
  $("note").textContent = "从下方选择图块，或上传自己的卫星图。";
  $("score").textContent = "";
  $("time").textContent = "本地推理";
  $("predict").disabled = true;
  $("predict").textContent = "开始识别";
  $("select").textContent = "上传图片";
  for (const el of $("examples").children) el.setAttribute("aria-pressed", "false");
  drawRows();
  showError();
  return revision;
}

async function choose(file, sampleButton) {
  const version = reset();
  if (!file || !file.size) return showError("图片为空，请重新选择。");
  if (file.size > 10 * 1024 * 1024) return showError("图片超过 10 MB，请压缩后再试。");
  if (!/\.(jpe?g|png|webp)$/i.test(file.name) || (file.type && !/^image\/(jpeg|png|webp)$/i.test(file.type)))
    return showError("仅支持 JPG、PNG 或 WebP 图片。");
  previewURL = URL.createObjectURL(file);
  const preview = $("preview");
  preview.src = previewURL;
  try {
    await preview.decode();
  } catch {
    if (version === revision) showError("图片损坏或无法预览，请重新选择。");
    return;
  }
  if (version !== revision) return;
  if (preview.naturalHeight * preview.naturalWidth > 16000000)
    return showError("图片超过 1600 万像素，请缩小后再试。");
  current = file;
  preview.hidden = false;
  $("empty").hidden = true;
  $("filename").textContent = file.name;
  $("size").textContent = (file.size / 1024).toFixed(1) + " KB · " + (sampleButton ? "演示图块" : "本地图片");
  $("dimensions").textContent = preview.naturalWidth + " × " + preview.naturalHeight + " px";
  $("winner").textContent = "图像已就绪";
  $("note").textContent = "点击下方按钮，查看模型预测的前三个类别。";
  $("select").textContent = "重新选择";
  $("predict").disabled = !online;
  sampleButton?.setAttribute("aria-pressed", "true");
  if (!online) showError("模型尚未连接，请检查服务并刷新页面。");
}

async function run() {
  if (!current || $("predict").disabled) return;
  const version = revision;
  const data = new FormData();
  data.append("image", current);
  showError();
  $("predict").disabled = true;
  $("predict").textContent = "识别中…";
  $("winner").textContent = "正在识别";
  $("note").textContent = "本机正在处理图片…";
  $("time").textContent = "计算中";
  $("score").textContent = "";
  drawRows();
  try {
    const response = await fetch("/predict", {method:"POST", body:data, signal:AbortSignal.timeout(20000)});
    const result = await response.json();
    if (version !== revision) return;
    if (!response.ok) throw new Error(result.error || "识别失败，请重新选择图片。");
    $("winner").textContent = result.name;
    $("score").textContent = (100 * result.confidence).toFixed(2) + "%";
    $("time").textContent = "推理 " + result.latency_ms.toFixed(2) + " ms";
    $("note").textContent = result.confidence < 0.70
      ? "第一名置信度低于 70%，建议对照原图复核。"
      : "置信度为模型在六个类别间分配的概率。";
    drawRows(result.top3);
  } catch (error) {
    if (version !== revision) return;
    $("winner").textContent = "识别失败";
    $("note").textContent = "可以换图或重试。";
    $("time").textContent = "未完成";
    showError(error.name === "Error" ? error.message : "无法获取结果，请检查本地服务后重试。");
  } finally {
    if (version === revision) {
      $("predict").disabled = false;
      $("predict").textContent = "再次识别";
    }
  }
}

async function sample(name, button) {
  const version = reset();
  try {
    const response = await fetch("/examples/" + encodeURIComponent(name));
    if (!response.ok) throw new Error();
    const blob = await response.blob();
    if (version === revision) await choose(new File([blob], name, {type:"image/jpeg"}), button);
  } catch {
    if (version === revision) showError("无法读取演示图，请上传本地图片。");
  }
}

async function init() {
  reset();
  try {
    const response = await fetch("/model-info");
    if (!response.ok) throw new Error();
    const info = await response.json();
    $("model").textContent = [info.model, info.experiment, "第 " + info.epoch + " 轮", info.device, info.size + " × " + info.size].join("  /  ");
    $("scope").textContent = "支持的类别有" + Object.values(info.labels).join("、") + "。普通风景照不在训练范围内。";
    $("health").textContent = "模型就绪";
    $("health").classList.add("ready");
    online = true;
    $("predict").disabled = !current;
    for (const name of info.examples) {
      const button = document.createElement("button");
      const image = document.createElement("img");
      image.alt = "";
      image.src = "/examples/" + encodeURIComponent(name);
      button.append(image, info.labels[name.split("_")[0]]);
      button.setAttribute("aria-pressed", "false");
      button.onclick = () => sample(name, button);
      $("examples").append(button);
    }
    const first = info.examples.findIndex(name => name.startsWith("Industrial_"));
    if (first >= 0 && revision === 1) {
      await sample(info.examples[first], $("examples").children[first]);
      if (current?.name === info.examples[first]) await run();
    }
  } catch {
    $("health").textContent = "连接失败";
    $("model").textContent = "模型不可用";
    showError("请启动本地服务，然后刷新页面。");
  }
}

$("predict").onclick = run;
$("help").onclick = () => $("guide").showModal();
$("select").onclick = $("drop").onclick = () => $("file").click();
$("file").onchange = event => {
  const file = event.target.files[0];
  if (file) choose(file);
  event.target.value = "";
};
$("drop").ondragover = event => { event.preventDefault(); $("drop").classList.add("drag"); };
$("drop").ondragleave = () => $("drop").classList.remove("drag");
$("drop").ondrop = event => {
  event.preventDefault();
  $("drop").classList.remove("drag");
  choose(event.dataTransfer.files[0]);
};
init();
