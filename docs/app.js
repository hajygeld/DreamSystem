"use strict";
(() => {
  const icons = {
    arrow: "M4 12h16m-6-6 6 6-6 6",
    external: "M5 19 19 5M6 5h13v13",
    prev: "M14 6l-6 6 6 6",
    next: "M10 6l6 6-6 6",
    pulse: "M1 12h4l2-5 3 12 3-16 3 13 2-7 2 3h3",
    layers: "M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5",
    moon: "M20.7 14a9 9 0 1 1-11-11 8 8 0 0 0 11 11zM17 2v6m-3-3h6",
    download: "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
    file: "M5 2h9l5 5v15H5zM13 2v6h6M9 12h6m-6 4h5",
    play: "M6 3l14 9-14 9z",
    reset: "M4 9a8.4 8.4 0 1 1 .7 8M4 3v7h7",
    close: "M6 6l12 12m0-12L6 18",
    check: "M4 13l5 5L20 6",
    book: "M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5Q17 3 12 6v14",
    shuffle: "M3 6h3c6 0 6 12 12 12h3m-3-3 3 3-3 3M3 18h3q2 0 4-3m4-6q2-3 4-3h3m-3-3 3 3-3 3",
  };
  const $ = (id) => document.getElementById(id);
  const all = (s) => [...document.querySelectorAll(s)];
  const icon = (name) =>
    `<svg aria-hidden="true" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.7" fill="${name === "play" ? "currentColor" : "none"}" stroke-linecap="round" stroke-linejoin="round"><path d="${icons[name]}"/></svg>`;
  all("[data-icon]").forEach((el) => (el.innerHTML = icon(el.dataset.icon)));
  const study = window.DREAM_STUDY;
  const pairs = study.pairs.map((pair, i) => ({ ...pair, id: i + 1 }));
  const names = [
    "Outdoors or nature",
    "Institutional places",
    "Home or domestic life",
    "Travel or vehicles",
    "Other people",
    "Conversation",
    "Emotion",
    "Eventfulness",
    "Work or study",
    "Food or eating",
  ];
  const detailNames = [0, 1, 2, 3, 9].map((i) => names[i]);
  const tag = (positive, yes = "Matched", no = "Missed") =>
    `<span class="badge ${positive ? "" : "miss"}">${icon(positive ? "check" : "close")}${positive ? yes : no}</span>`;
  const pct = (value, n = 1) => (value * 100).toFixed(n) + "%";

  function scoreCard(method, same) {
    const replay = method === "separate";
    const pool = pairs.filter((r) => (!same && !replay) || r.separate);
    const correct = pool.filter((r) => r[method].hit).length;
    const count = new Set(pool.map((r) => r.who)).size;
    const title = replay ? "Each night read separately" : "Original benchmark";
    const mode = !replay && same ? "subset" : method;
    const link = "#pairs/" + mode + "/" + pool[0].id;
    const dots = pool
      .map((r) => {
        const label = `Pair ${r.id} · Sleeper ${r.who} · Nights ${r.nights.join(" and ")} · ${r[method].hit ? "Matched" : "Missed"}`;
        return `<a class="dot ${r[method].hit ? "" : "wrong"}" href="#pairs/${mode}/${r.id}" aria-label="${label}" title="${label}"></a>`;
      })
      .join("");
    return `<article class="panel score ${method}">
      <div class="score-head"><button data-to="${link}"><span data-icon>${icon(replay ? "moon" : "layers")}</span>${title}</button>
        <a class="open-score" aria-label="Explore ${title.toLowerCase()}" href="${link}">${icon("external")}</a></div>
      <div class="score-body"><div><div class="percent">${((100 * correct) / pool.length).toFixed(1)}<span>%</span></div>
        <p class="counts"><strong>${correct} of ${pool.length}</strong> pairs matched</p></div>
        <div class="matrix" role="group" aria-label="${title} pairs">${dots}</div></div>
      <p class="insight"><strong>${count} sleepers</strong><span>${replay ? "Only earlier EEG and the current night" : "EEG processed across the full series"}</span></p>
    </article>`;
  }
  function overview(same) {
    $("scores").innerHTML = scoreCard("original", same) + scoreCard("separate", same);
    all("[data-cohort]").forEach((b) =>
      b.setAttribute("aria-pressed", same === (b.dataset.cohort === "same")),
    );
    $("cohort-text").textContent = same
      ? "On the same 37 pairs, separate readings retained 28 of the original 31 matches. The replay tests whether each night can be read in isolation."
      : "Both tests used earlier reports from the same home study. Requiring three earlier nights left 37 eligible pairs. Select a dot to see the comparison.";
  }
  overview(false);

  // Keep the case numbers stable across methods. A URL specifies the case, never a row in a filtered list.
  let pairID = 0,
    detailID = 1,
    filter = "all",
    currentView;
  const pad = (n) => String(n).padStart(2, "0");
  function steps(i, n, kind) {
    return `<div class="navsteps"><button class="icon-btn" data-${kind}="-1" aria-label="Previous ${kind}" ${i === 0 ? "disabled" : ""}>${icon("prev")}</button>
      <span class="small">${i + 1} of ${n}</span>
      <button class="icon-btn" data-${kind}="1" aria-label="Next ${kind}" ${i === n - 1 ? "disabled" : ""}>${icon("next")}</button></div>`;
  }
  function grid(rows, id, selector, kind) {
    return (
      `<div class="case-grid" role="group" aria-label="Choose a ${kind}">` +
      rows
        .map((r) => {
          const status = selector(r);
          const hint = kind === "pair" ? "Nights " + r.nights.join(" and ") : "Night " + r.night;
          const outcome =
            kind === "pair"
              ? status
                ? "Matched"
                : "Missed"
              : status === null
                ? "Unchanged support"
                : status
                  ? "Gain"
                  : "Loss";
          const label = `${kind} ${r.id} · Sleeper ${r.who} · ${hint} · ${outcome}`;
          return `<button title="${label}" aria-label="${label}" data-choose="${kind}" data-id="${r.id}" ${r.id === id ? 'aria-current="true"' : ""} class="${status === null ? "neutral" : status ? "" : "miss"}">${pad(r.id)}</button>`;
        })
        .join("") +
      "</div>"
    );
  }
  const meter = (n) =>
    `<div class="indicator">${n}${[1, 2, 3].map((k) => `<i class="pip ${k <= n ? "filled" : ""}"></i>`).join("")}</div>`;
  const method = () => ($("method").value === "separate" ? "separate" : "original");
  const inScope = (r) => $("method").value === "original" || Boolean(r.separate);
  function sleeperList(reset) {
    const old = $("person").value;
    const ids = new Set(pairs.filter(inScope).map((r) => r.who));
    $("person").innerHTML =
      '<option value="all">All sleepers</option>' +
      [...ids].map((i) => `<option value="${i}">Sleeper ${i}</option>`).join("");
    if (!reset && ids.has(Number(old))) $("person").value = old;
  }
  function eligible() {
    const who = $("person").value,
      out = $("outcome").value,
      key = method();
    return pairs.filter(
      (r) =>
        inScope(r) &&
        (who === "all" || r.who === Number(who)) &&
        (out === "all" || r[key].hit === (out === "hit")),
    );
  }
  const signed = (n, digits) =>
    (n < 0 ? "−" : n > 0 ? "+" : "") + Math.abs(n).toFixed(digits);
  const coordinates = (xs) => "(" + xs.map((x) => signed(x, 6)).join(", ") + ")";

  function weightPlot(r, key) {
    const { weights } = r[key];
    // Use one fixed axis across methods and pairs. Each centered weight has magnitude ≤ 0.5.
    const bar = (w) => {
      const color = w < 0 ? "var(--lilac)" : "var(--mint)";
      const left = 50 + 100 * Math.min(0, w);
      return `<span class="coefficient" role="cell">
        <span class="axis" aria-hidden="true"><i style="left:${left}%;width:${Math.abs(w) * 100}%;background:${color}"></i></span>
        <span>${signed(w, 4)}</span></span>`;
    };
    return `<div class="weights" role="table" aria-label="Signed weights for earlier diary entries">
      <div role="row"><span role="columnheader">Diary</span>
      ${r.nights.map((n) => `<span role="columnheader">Night ${n}</span>`).join("")}</div>
      ${r.diary.map((n, i) => `<div role="row"><span role="rowheader">Night ${n}</span>${bar(weights[0][i])}${bar(weights[1][i])}</div>`).join("")}
    </div>
    <p class="small">Each bar starts at zero. Positive weights add the earlier report’s difference from the diary average. Negative weights subtract it.</p>`;
  }

  function example(id) {
    const r = pairs[id - 1];
    all("[data-example]").forEach((b) => b.setAttribute("aria-pressed", Number(b.dataset.example) === id));
    $("example").innerHTML = `${weightPlot(r, "separate")}
      <div class="split">${tag(r.separate.hit)}
      <a class="link" href="#pairs/separate/${id}">Inspect pair ${id} ${icon("arrow")}</a></div>`;
  }
  example(8);

  function trace(r, key) {
    const { prediction, margin } = r[key];
    const [a, b] = r.nights;
    const delta = prediction[0].map((x, i) => x - prediction[1][i]);
    return `<details class="disclosure trace">
      <summary>How did the diary shape each prediction?</summary>
      <p>The reader calculated these weights from EEG, recording order and sleep stage. Only the ${r.history} earlier reports shown here contributed to the predictions.</p>
      ${weightPlot(r, key)}
      <p>Each reading is a weighted sum of the earlier reports’ two scene coordinates relative to the diary average.</p>
      <dl>
        <dt>Prediction for night ${a}</dt><dd>${coordinates(prediction[0])}</dd>
        <dt>Prediction for night ${b}</dt><dd>${coordinates(prediction[1])}</dd>
        <dt>Predicted difference</dt><dd>${coordinates(delta)}</dd>
        <dt>Withheld report difference</dt><dd>${coordinates(r.reportDelta)}</dd>
        <dt>Dot product</dt><dd>${margin > 0 ? "+" : ""}${margin.toPrecision(5)}</dd>
      </dl>
      <p>Both differences use night ${a} minus night ${b}. The two withheld reports enter only at scoring. The ${margin > 0 ? "positive dot product favors the correct pairing" : "negative dot product favors the swapped pairing"}. The display rounds the numbers after scoring.</p>
      <a class="link" href="Methods.html#architecture">Read the model architecture ${icon("arrow")}</a>
      <code>python trace_pair.py ${r.id} --method ${key}</code>
    </details>`;
  }

  function showPair(id, save = true) {
    const key = method(),
      rows = eligible();
    const r = rows.find((v) => v.id === id) || rows[0];
    if (!r) {
      $("pair-body").innerHTML =
        '<p class="panel" role="status">No comparisons match these filters. Choose a different outcome or reset the filters.</p>';
      return;
    }
    pairID = r.id;
    if (save) history.replaceState(null, "", "#pairs/" + $("method").value + "/" + pairID);
    const { hit, rank, direction } = r[key],
      [a, b] = r.nights;
    const headers = ["Detail", "EEG prediction", "Night " + a, "Night " + b, "Direction"];
    const dots = grid(rows, pairID, (v) => v[key].hit, "pair");
    const predicted = (i) =>
      direction[i] === 0 ? "No change" : direction[i] > 0 ? "More" : "Less";
    const table = rank
      .map((i) => {
        const x = r.ratings[0][i],
          y = r.ratings[1][i],
          sign = (x - y) * direction[i];
        const status =
          x === y ? "Equal ratings" : sign > 0 ? "Agrees" : sign < 0 ? "Disagrees" : "No direction";
        return `<tr><th scope="row">${names[i]}</th><td>${predicted(i)}</td><td>${meter(x)}</td><td>${meter(y)}</td><td><span class="${sign > 0 ? "good" : sign < 0 ? "bad" : ""}">${status}</span></td></tr>`;
      })
      .join("");
    const changed = rank
      .filter((i) => direction[i] !== 0)
      .slice(0, 2)
      .map((i) => (predicted(i) + " " + names[i]).toLowerCase())
      .join(" and ");
    const model =
      key === "separate"
        ? "Each reading used just one of the two test recordings and their shared earlier history."
        : "EEG processing used the sleeper’s full series. The calibration reports all preceded both nights.";
    const flip = key === "separate" ? "original" : "separate";
    $("pair-body").innerHTML =
      `<div class="tools"><p class="small">${rows.filter((row) => row[key].hit).length} matched · ${rows.filter((row) => !row[key].hit).length} missed &nbsp; / &nbsp; Study pair numbers</p>${steps(rows.indexOf(r), rows.length, "pair")}</div>
      ${dots}
      <article class="panel reading">
        <div class="split"><h2>Nights ${a} and ${b}</h2>${tag(hit)}</div>
        <p class="small" aria-live="polite">Pair ${pad(pairID)} for sleeper ${r.who} · ${r.stage} sleep · ${r.history} earlier diary entries</p>
        <div class="pair-summary"><p>For night ${a} compared with night ${b}, the two strongest predictions were <strong>${changed}</strong>.</p>
        <p class="small">${hit ? "The two reports matched the correct nights." : "The system assigned each report to the other night."} The overall decision uses two scene coordinates. Individual details can disagree with it.</p></div>
        ${trace(r, key)}
        <div class="table-wrap"><table aria-label="Predicted changes and blinded report ratings"><thead><tr>${headers.map((h) => `<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>${table}</tbody></table></div>
        <p class="small">Blinded AI ratings range from 0 (absent) to 3 (dominant). Rows are ordered by the magnitude of the predicted change. Equal ratings give no direction to check.</p>
        <details class="disclosure"><summary>What do the ten ratings mean?</summary>
          <p>${model} The ten rows help interpret a single two-coordinate prediction. Each row estimates which report describes more of that detail.</p>
          <p>Other sleepers’ reports supplied the mapping from coordinates to ratings. The ratings of these two reports were withheld until scoring. Raw EEG and report text are omitted. Sleeper numbers follow the full 13-person study.</p></details>
        ${r[flip] ? `<p class="disclosure"><a href="#pairs/${flip}/${r.id}" class="link">Open this pair with ${flip === "original" ? "the original benchmark" : "separate readings"} ${icon("arrow")}</a></p>` : ""}
      </article>`;
  }
  function resetPairs(key, id, save = true) {
    $("method").value = key;
    $("outcome").value = "all";
    sleeperList(true);
    showPair(id, save);
  }
  $("method").onchange = () => {
    sleeperList(false);
    showPair(pairID);
  };
  $("person").onchange = $("outcome").onchange = () => showPair(pairID);
  $("clear").onclick = () => resetPairs("separate", 0);
  let control = "shuffle";
  function chart() {
    all("[data-control]").forEach((b) =>
      b.setAttribute("aria-pressed", b.dataset.control === control),
    );
    const hist = study.controls[control].map(BigInt);
    const sum = (rows) => rows.reduce((a, b) => a + b, 0n);
    const total = sum(hist),
      max = Number(hist.reduce((a, b) => (a > b ? a : b)));
    const ratio = (v) => Number(v) / Number(total);
    const threshold = Number($("cutoff").value);
    const mean = ratio(sum(hist.map((n, i) => BigInt(i) * n)));
    const tail = ratio(sum(hist.slice(threshold)));
    const p = ratio(sum(hist.slice(28)));
    const metric = (label, n) => `<div class="metric">${label}<b>${n}</b></div>`;
    $("control-note").textContent =
      control === "shuffle"
        ? "Every permitted ordering of recordings counts, including the original ordering."
        : "Recordings rotate in their recorded order. Every possible shift counts, including no shift.";
    $("stat-metrics").innerHTML =
      metric("Observed", "75.7%") +
      metric("Control average", pct(mean / 37)) +
      metric("Exact p at 28", p.toFixed(4));
    $("chart-label").textContent =
      "The tallest bar represents " + pct(max / Number(total), 2) + " of all reassignments.";
    $("histogram").innerHTML = hist
      .map((v, i) => {
        const label = `${i} matches · ${pct(ratio(v), 3)} of reassignments`;
        return `<button tabindex="-1" data-bin="${i}" class="bin ${i >= threshold ? "selected" : ""} ${i === threshold ? "active" : ""}" aria-label="${label}" data-label="${i} matches · ${pct(ratio(v), 3)}"><i style="height:${(100 * Number(v)) / max}%"></i></button>`;
      })
      .join("");
    $("ticks").innerHTML = [0, 5, 10, 15, 20, 25, 30, 35, 37]
      .map((i) => `<span style="left:${(i / 37) * 100}%">${i}</span>`)
      .join("");
    $("cut-label").textContent = threshold;
    $("tail").innerHTML =
      `<strong>${tail > 0 && tail < 0.00001 ? "Less than 0.001%" : pct(tail, 3)}</strong> of reassignments reached ${threshold} or more matches. ${threshold === 28 ? "This is the observed threshold." : "You are exploring a hypothetical threshold. The study observed 28."}`;
    $("observed").disabled = threshold === 28;
  }
  $("cutoff").oninput = chart;
  $("observed").onclick = () => {
    $("cutoff").value = 28;
    chart();
  };
  const details = study.details.map((r, i) => ({ ...r, id: i + 1 }));
  const right = (r, k) => r.ratings[r[k]] >= 2;
  function change(r) {
    if (right(r, "model") === right(r, "diary")) return null;
    return right(r, "model");
  }
  const examples = () => details.filter((r) => filter === "all" || change(r) !== null);
  function single(id) {
    const rows = examples(),
      r = rows.find((row) => row.id === id) || rows[0];
    detailID = r.id;
    const choice = (label, key) =>
      `<div class="choice"><span class="small">${label}</span><b>${detailNames[r[key]]}</b>${tag(right(r, key), "Supported", "Unsupported")}</div>`;
    const update =
      change(r) === null
        ? r.model === r.diary
          ? "Both methods picked the same detail."
          : "The choice changed. Its support status stayed the same."
        : change(r)
          ? "EEG corrected the diary’s choice."
          : "EEG replaced a supported diary choice with an unsupported one.";
    $("detail-body").innerHTML = `<div class="tools">
      <div class="switch" role="group" aria-label="Detail test cases">
        <button aria-pressed="${filter === "all"}" data-focus="all">All 61 nights</button>
        <button aria-pressed="${filter === "changed"}" data-focus="changed">Gain &amp; loss</button>
      </div>${steps(rows.indexOf(r), rows.length, "night")}</div>
      <p class="small">Select a case number. Green marks the gain, orange the loss. Other nights kept the same support status.</p>
      ${grid(rows, r.id, change, "night")}
      <h2>Night ${r.night} for sleeper ${r.who}</h2>
      <p class="small" aria-live="polite">Case ${r.id} · ${r.history} earlier reports · ${update}</p>
      <div class="choices">${choice("Diary alone", "diary")}${choice("Diary + EEG", "model")}</div>
      <table aria-label="Five detail ratings"><thead><tr><th>Detail</th><th>Blinded rating</th><th>Supported?</th></tr></thead>
        <tbody>${r.ratings.map((x, i) => `<tr><th scope="row">${detailNames[i]}</th><td>${meter(x)}</td><td class="${x >= 2 ? "good" : ""}">${x >= 2 ? "Yes" : "No"}</td></tr>`).join("")}</tbody></table>
      <p class="small">A blinded AI rating of 2 or 3 supports the choice. Ratings are used only to score the held-out report. The reader uses earlier reports plus comparisons of six- and twelve-second EEG segments.</p>`;
  }
  const stepsInfo = [
    [
      "Read the EEG",
      "Sleep EEG",
      "Five decoders",
      "Five fine-tuned versions of the REVE-large transformer read two seconds of brain activity at a time. The system combines their outputs into 15 representations of each night. Some describe the whole recording. Others preserve how the signal changed over time.",
      "pulse", "layers", "→",
    ],
    [
      "Encode the diary",
      "Earlier reports",
      "Two coordinates",
      "M-CLIP encodes each earlier dream report in the sleeper’s language. A transformation maps it into the same visual space used in decoder training. Two numbers locate each report along broad scene dimensions.",
      "book", "layers", "→",
    ],
    [
      "Personalize the reading",
      "EEG weights",
      "Earlier reports",
      "For each of the 15 representations, the reader compares nights four ways and applies nine weighting rules. It averages all 540 combinations. The resulting weights determine how much each earlier report contributes to the prediction. The neural networks stay fixed.",
      "pulse", "book", "×",
    ],
    [
      "Reveal both reports",
      "Direct",
      "Swapped",
      "Once both predictions are fixed, the scoring step compares the two possible ways to pair reports with nights. With each recording processed separately, Dream System matched 28 of 37 pairs. You can inspect the weights behind each match and miss.",
      "check", "shuffle", "or",
    ],
  ];
  const modal = $("modal");
  // Every eligible pair is shown once before a reshuffle. Hide the two actual report labels.
  let queue = [],
    trial;
  function challenge() {
    if (!queue.length) {
      queue = pairs.filter((r) => r.separate);
      for (let i = queue.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [queue[i], queue[j]] = [queue[j], queue[i]];
      }
    }
    const r = queue.pop();
    trial = { pair: r, first: Math.random() < 0.5 ? 0 : 1 };
    const [a, b] = r.nights;
    const rows = r.separate.rank
      .map((i) => {
        const prediction = r.separate.direction[i];
        return `<tr><th scope="row">${names[i]}</th><td>${prediction > 0 ? "More" : prediction < 0 ? "Less" : "Equal"}</td>
        <td>${r.ratings[trial.first][i]}</td><td>${r.ratings[1 - trial.first][i]}</td></tr>`;
      })
      .join("");
    openDialog(`<div class="challenge">
      <h2 id="modal-title">Which report belongs to night ${a}?</h2>
      <p>Read the EEG predictions for night ${a} compared with night ${b}. The strongest changes come first. Compare them with two reports rated from 0 (absent) to 3 (dominant).</p>
      <table><thead><tr><th>Detail</th><th>EEG</th><th>Report A</th><th>Report B</th></tr></thead><tbody>${rows}</tbody></table>
      <div class="actions"><button class="outline" data-answer="0">Report A</button>
      <button class="outline" data-answer="1">Report B</button></div>
      <p class="small">The reports are shown in random order. Your choices stay in this browser session.</p>
    </div>`);
  }
  function reveal(answer) {
    const { pair: r, first } = trial;
    const label = first === 0 ? "A" : "B";
    const correct = first === answer;
    openDialog(`<div class="challenge">
      <h2 id="modal-title">Night ${r.nights[0]} went with report ${label}.</h2>
      <div class="reveal">
        <strong class="${correct ? "good" : "bad"}">${correct ? "You matched the pair." : "You chose the other report."}</strong>
        <p>Dream System ${r.separate.hit ? "matched both reports to their nights." : "swapped the two reports."} It uses the overall difference in two scene coordinates. The ten ratings help interpret that decision.</p>
      </div>
      <p>Dream System used ${r.history} earlier diary entries from sleeper ${r.who}. It processed each test recording separately and withheld both reports until scoring. Your choice has no effect on study results.</p>
      <div class="actions"><a class="link" data-review="${r.id}" href="#pairs/separate/${r.id}">Review pair ${pad(r.id)} ${icon("arrow")}</a>
      <button class="primary" data-try>Another pair</button></div>
    </div>`);
  }
  function openDialog(html) {
    $("modal-content").innerHTML = html;
    if (!modal.open) modal.showModal();
    $("close").focus();
  }
  function tour(n) {
    const [title, a, b, text, left, right, connector] = stepsInfo[n];
    const item = (type, label) => `<div>${icon(type)}${label}</div>`;
    openDialog(`<h2 id="modal-title">${title}</h2>
      <div class="flow">${item(left, a)}${connector}${item(right, b)}</div>
      <p>${text}</p><div class="actions">${n ? `<button class="outline" data-step="${n - 1}">Back</button>` : ""}
      ${n === stepsInfo.length - 1 ? `<a class="primary" href="#pairs/separate/8">Explore pairs ${icon("arrow")}</a>` : `<button class="primary" data-step="${n + 1}">Next ${icon("arrow")}</button>`}</div>`);
  }
  $("cite").onclick = () =>
    openDialog(`<h2 id="modal-title">Cite &amp; reproduce</h2>
    <p class="small">If Dream System contributes to your research, please cite the version you used. Citation is optional.</p>
    <p>Geldimuradov, Hajymyrat (Ata). Dream System. Version 0.1.1, 2026. ${study.doi ? `<a href="https://doi.org/${study.doi}">${study.doi}</a>` : ""}</p>
    <p>This download includes the latest numerical tie fix and training overlap analysis. Zenodo preserves the original release. Extract the bundle and run these commands from its root with Python 3.10 or newer. The included numerical inputs work on CPU.</p>
    <code>python -m pip install -r requirements.txt\npython trace_pair.py 8\npython run.py --exact --events --experiments</code>
    <p class="small">To <a href="Methods.html#recordings">start from raw EEG</a>, you’ll need the original LODE recordings and five decoder checkpoints. ${study.doi ? `Download <a href="https://doi.org/${study.doi}">DreamSystem-decoders-0.1.1.zip</a> (7.9 GB) from Zenodo.` : "The checkpoints are outside this download."}</p>
    <p class="small"><a href="CITATION.cff" download>Citation file</a> · <a href="LICENSE.txt">MIT License for code</a> · <a href="DreamSystem.zip.sha256" download>SHA-256</a></p>
    <div class="actions"><a href="DreamSystem.zip" download class="primary">${icon("download")}Research bundle</a></div>`);
  $("close").onclick = () => modal.close();
  modal.onclick = (e) => {
    if (e.target === modal) {
      const box = modal.getBoundingClientRect();
      if (
        e.clientX < box.left ||
        e.clientX > box.right ||
        e.clientY < box.top ||
        e.clientY > box.bottom
      )
        modal.close();
    }
  };
  document.addEventListener("click", (e) => {
    const review = e.target.closest("[data-review]");
    if (review) {
      e.preventDefault();
      history.pushState(null, "", review.hash);
      route();
      return;
    }
    const button = e.target.closest("button");
    if (!button) return;
    const b = button.dataset;
    if (b.to) location.hash = b.to;
    if (b.cohort) overview(b.cohort === "same");
    if ("tour" in b) tour(0);
    if (b.example) example(+b.example);
    if ("try" in b) challenge();
    if ("answer" in b) reveal(Number(b.answer));
    if ("step" in b) tour(+b.step);
    if (b.control) {
      control = b.control;
      chart();
    }
    if ("bin" in b) {
      $("cutoff").value = b.bin;
      chart();
    }
    if (b.focus) {
      filter = b.focus;
      single(0);
    }
    if (b.choose) {
      b.choose === "pair" ? showPair(+b.id) : single(+b.id);
    }
    if (b.pair || b.night) {
      const list = b.pair ? eligible() : examples();
      const i = list.findIndex((r) => r.id === (b.pair ? pairID : detailID));
      const next = list[i + Number(b.pair || b.night)];
      if (next) b.pair ? showPair(next.id) : single(next.id);
    }
    if (!button.isConnected && e.detail === 0) {
      const key = Object.keys(b)[0];
      const replacement = all("button[data-" + key + "]").find(
        (v) => v.dataset[key] === b[key] && v.dataset.id === b.id && !v.disabled,
      );
      (
        replacement || document.querySelector(".view:not([hidden]) .case-grid [aria-current]")
      )?.focus({ preventScroll: true });
    }
  });
  function route() {
    const [key, mode, id] = location.hash.slice(1).split("/");
    if (key === "main") {
      $("main").focus();
      return;
    }
    const view = ["pairs", "evidence", "details"].includes(key) ? key : "overview";
    if (modal.open) modal.close();
    all(".view").forEach((el) => (el.hidden = el.id !== view));
    all("nav a").forEach((a) =>
      a.hash === "#" + view
        ? a.setAttribute("aria-current", "page")
        : a.removeAttribute("aria-current"),
    );
    if (view === "pairs")
      resetPairs(["original", "subset"].includes(mode) ? mode : "separate", Number(id), false);
    if (view === "evidence") chart();
    if (view === "details") single(detailID);
    document.title = "Dream System · " + document.querySelector("nav [aria-current]").textContent;
    if (currentView) $("main").focus({ preventScroll: true });
    currentView = view;
    window.scrollTo(0, 0);
  }
  addEventListener("hashchange", route);
  route();
})();
