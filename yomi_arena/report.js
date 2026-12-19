function el(tag, ...children) {
  const node = document.createElement(tag);
  node.append(...children);
  return node;
}

function source(url) {
  if (!url.startsWith("https://") && !url.startsWith("http://")) return "出典 " + url;
  const link = el("a", "出典");
  link.href = url;
  return link;
}

function verdict([label, marks]) {
  if (!marks) return label;
  const span = el("span", el("b", marks[0]), el("b", marks[1]));
  span.setAttribute("role", "img");
  span.setAttribute("aria-label", label);
  span.title = label;
  return span;
}

function article({id, judge, text, url, score, readings}, a, b, verdicts) {
  const header = el("header", el("h5", "Text #" + id), el("small", "Judge · " + judge));
  header.lang = "en";
  const quote = el("blockquote", el("p", text), el("small", source(url)));
  const points = el("span", el("b", score[a]), "–", el("b", score[b]));
  const head = el("thead", el("tr", el("th", "ID"), el("th", "A"), el("th", points), el("th", "B")));
  head.lang = "en";
  const body = el("tbody");
  for (const [intervalId, A, B, code] of readings) {
    const kana = {A, B};
    const marks = verdict(verdicts[code]);
    body.append(el("tr", el("td", intervalId), el("td", kana[a]), el("td", marks), el("td", kana[b])));
  }
  return el("article", header, quote, el("table", head, body));
}

function matchup(button) {
  const cell = button.closest("td");
  const row = cell.parentElement.querySelector("th");
  const col = cell.closest("table").tHead.rows[0].cells[cell.cellIndex].querySelector("small");
  const player = (side, label) => el("span", el("small", side), ...label.cloneNode(true).childNodes);
  const title = el("h4", player("A", row), player("B", col));
  title.className = "matchup";
  title.id = "matchup";
  return title;
}

function showPair(button) {
  const {texts, intervals, counts, examples} = JSON.parse(document.getElementById(button.dataset.pair).textContent);
  // ペア内の順序から、行が A、列が B になるように表示する。
  const [a, b] = button.hasAttribute("data-reverse") ? ["B", "A"] : ["A", "B"];
  const verdicts = {
    [a]: ["A only", "✓×"], [b]: ["B only", "×✓"], AB: ["Both", "✓✓"],
    NONE: ["Neither", "××"], UNKNOWN: ["Unknown"]
  };
  const summary = el("p", "Interval verdicts · ", el("b", texts), texts === 1 ? "\u00a0text · " : "\u00a0texts · ",
                     el("b", intervals), intervals === 1 ? "\u00a0interval" : "\u00a0intervals", el("br"));
  summary.className = "verdict-counts";
  summary.lang = "en";
  for (const [code, [label]] of Object.entries(verdicts)) {
    if (code !== a) summary.append(" ");
    summary.append(el("span", label + " ", el("b", counts[code] ?? 0)));
  }
  const articles = examples.map(item => article(item, a, b, verdicts));
  panel.replaceChildren(matchup(button), summary, ...articles, panel.lastElementChild);
}

const panel = document.getElementById("examples");
panel.addEventListener("beforetoggle", event => {
  if (event.newState === "closed") panel.scrollTop = 0;
});
for (const button of document.querySelectorAll(".crosstable button")) {
  button.popoverTargetElement = panel;
  button.addEventListener("click", () => showPair(button));
}
