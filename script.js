/* ==========================================================================
   Priyanshu Dubey — Portfolio
   Project data + rendering + dynamic GitHub stats. No dependencies.
   ========================================================================== */

const SITE_CONFIG = {
  githubUser: "priyanshuuu-86",
  repo: "priyanshu-dubey-portfolio",
  branch: "main",
  linkedin: "https://www.linkedin.com/in/priyanshu-dubey-773224274",
  email: "priyanshudubey8866@gmail.com",
  // Live Streamlit Community Cloud URLs (deployed from this repository).
  live: {
    da1: "https://priyanshu-dubey-portfolio-xebwdjdisbr2cszc6ewyk9.streamlit.app/",
    da2: "https://priyanshu-dubey-portfolio-cginjw5hutgfgenlhxmwtg.streamlit.app/",
    ds1: "https://priyanshu-dubey-portfolio-whl2a3izghci6s7fsdinzt.streamlit.app/",
    ds2: "https://priyanshu-dubey-portfolio-baedjmttczv5ncwijboptu.streamlit.app/"
  }
};

const PROJECTS = [
  {
    id: "da1",
    num: "01",
    type: "DA",
    typeLabel: "Data Analyst",
    kicker: "Data Analyst · Customer analytics & retention",
    title: "Revenue-at-Risk & Customer Retention Control Tower",
    tagline: "Which customers carry the revenue — and which ones are quietly walking away?",
    folder: "01-retention-control-tower",
    thumb: "assets/da1-pareto.png",
    thumbAlt: "Pareto curve showing the top 10% of customers drive 63.9% of revenue",
    metrics: [
      { value: "£1.82M", label: "active revenue sitting in 1,562 high-risk accounts", tone: "coral" },
      { value: "63.9%", label: "of revenue comes from the top 10% of customers", tone: "teal" },
      { value: "39.8% vs 69.2%", label: "backtest retention — high-risk vs low-risk accounts", tone: "" }
    ],
    tags: ["SQL", "Python", "pandas", "DuckDB", "Streamlit", "Cohorts & pareto"],
    caseStudy: {
      problem: "A UK online gift-wholesaler (UCI Online Retail II) had no view of which accounts were slipping away. Leadership wanted to know how much revenue was exposed, which customers to call first, and whether a risk tier actually predicts who leaves.",
      approach: [
        "Cleaned <b>1,067,371 raw invoice lines</b> into <b>1,007,910 valid lines</b> (£20.46M) and <b>779,423 identified-customer lines</b> (£17.37M, 5,878 customers, 36,969 invoices).",
        "Fixed a snapshot at <b>9 Dec 2011</b>: recency as of 10 Dec, 90-day revenue trend, RFM segments and a risk score (0–50 recency + 0–35 revenue decline).",
        "Separated the active base (4,264 customers / £8.58M) from lapsed accounts (1,614 / £1.29M historic); value is used only for prioritisation and <i>revenue at risk</i>, never inside the risk score.",
        "Backtested the scoring at a September snapshot and followed every account for 90 days.",
        "Built a 5-page Streamlit dashboard (Overview, Retention & Risk, Segments & Cohorts, Account Explorer, Methodology) with SQL layers and 11 invariant tests."
      ],
      results: [
        "<b>High risk:</b> 1,562 customers holding <b>£1.824M</b> — 21.3% of active revenue. <b>Medium risk:</b> 624 customers / £0.872M.",
        "The top 1% / 10% / 20% of customers generate <b>32.0% / 63.9% / 77.2%</b> of revenue; 72.4% of customers are repeat buyers.",
        "Backtest: high-risk accounts retained <b>39.8%</b> vs 66.7% medium and <b>69.2%</b> low — a 29.4 pp gap; forward 90-day revenue £356 vs £764 vs £1,466.",
        "November peaks at £1.166M (2010) and £1.156M (2011, −0.9%); cohort month-1 retention 21.5%, month-12 19.5%."
      ],
      limits: "Observational and snapshot-based — risk tiers prioritise outreach, they do not prove a customer will churn. Guest sales (15.1% of revenue) carry no customer ID and are excluded from customer analysis; December 2011 is partial and excluded.",
      figures: [
        { src: "assets/da1-pareto.png", alt: "Pareto chart of customer revenue concentration", caption: "Pareto: the top 10% of customers drive 63.9% of revenue" },
        { src: "assets/da1-backtest.png", alt: "Backtest retention by risk tier", caption: "Backtest at a September snapshot: high-risk retention 39.8% vs 69.2% low-risk" },
        { src: "assets/da1-risk-tiers.png", alt: "Revenue and customers by risk tier", caption: "Risk tiers combine recency and 90-day revenue decline" }
      ],
      note: "Stack: Python ETL, SQL, Matplotlib, Plotly, Streamlit · 11 invariant tests pass · raw UCI data not committed."
    }
  },
  {
    id: "da2",
    num: "02",
    type: "DA",
    typeLabel: "Data Analyst",
    kicker: "Data Analyst · Operations & customer experience",
    title: "E-commerce Fulfilment & Customer Experience Control Tower",
    tagline: "A late delivery is rare — and it produces more than a third of all 1-star reviews.",
    folder: "02-fulfilment-control-tower",
    thumb: "assets/da2-review-lateness.png",
    thumbAlt: "Average review score and one-star share by lateness bucket",
    metrics: [
      { value: "6.77%", label: "of delivered orders arrived after the promised date", tone: "coral" },
      { value: "36.7%", label: "of 1-star reviews come from the 6.8% of orders delivered late", tone: "coral" },
      { value: "20.8% vs 5.4%", label: "late rate when the seller misses the handoff deadline vs on time", tone: "teal" }
    ],
    tags: ["SQL (DuckDB)", "Python", "pandas", "Plotly", "Streamlit", "A/B-grade honesty"],
    caseStudy: {
      problem: "Olist, a Brazilian marketplace, promises a delivery date at checkout across ~99k orders and eight relational tables. Operations could not tell whether lateness came from the seller's handoff, the carrier's transit, or particular regions and categories — nor what lateness does to reviews and repeat buying.",
      approach: [
        "Joined <b>8 Olist tables</b> at order grain (99,441 orders; payments summed, items rolled up, 551 duplicate review rows removed) into orders_enriched and items_enriched.",
        "Defined <i>late</i> as delivered after the promised calendar date on 96,470 delivered orders; decomposed each order into approval, seller-handoff and carrier-transit days.",
        "Built four DuckDB SQL layers: monthly KPIs, state scorecard, category scorecard and seller scorecard.",
        "Quantified the review and 180-day repeat-purchase effect of lateness using a mature first-order cohort (62,297 customers).",
        "Shipped a 6-page Streamlit control tower with filters and an exportable seller watchlist; 9 invariant tests."
      ],
      results: [
        "<b>6,534 of 96,470 delivered orders (6.77%)</b> were late; late orders take 34.0 days end-to-end vs 11.0 on time and arrive 10.6 days past the promise.",
        "Average review <b>2.27 vs 4.29</b> on time; 1-star share <b>52.5% vs 6.6%</b>. Even 1–3 days late drops the average to 3.29 (24.9% 1-star).",
        "Seller handoffs after the shipping deadline (9.0% of orders) arrive late <b>20.8% of the time vs 5.4%</b> — about 3.9× — and explain 27.8% of late deliveries.",
        "Late rate spiked to <b>19.0% in March 2018</b>, then fell to 1.2% by June 2018.",
        "Worst states (≥300 orders): AL 21.4%, MA 17.4%, SE 15.2%; RJ is the exposure (12.1% late across 12,350 orders, R$2.06M). Audio 11.9% is the worst late category; office furniture has the lowest review (3.65).",
        "<b>Honest repeat result:</b> 180-day repeat 2.75% on time vs 2.39% late — a 0.36 pp gap, too small to claim churn."
      ],
      limits: "Observational public data (2016–2018); late delivery is not randomly assigned; seller rankings are noisy below 30 orders; no cost or margin data, and GMV in R$ is not profit.",
      figures: [
        { src: "assets/da2-review-lateness.png", alt: "Review score and one-star share by lateness bucket", caption: "Even 1–3 days late cuts the average review to 3.29 and puts 1-star share at 25%" },
        { src: "assets/da2-handoff.png", alt: "Handoff effect and stage decomposition", caption: "Late handoffs: 20.8% late vs 5.4%; transit is where late orders lose the most days" },
        { src: "assets/da2-monthly.png", alt: "Monthly orders and late-delivery rate", caption: "Late rate spiked to 19% in March 2018, then fell to 1.2% by June" }
      ],
      note: "Stack: DuckDB SQL, Python, pandas, Matplotlib, Plotly, Streamlit · 9 invariant tests pass · raw Olist CSVs not committed."
    }
  },
  {
    id: "ds1",
    num: "03",
    type: "DS",
    typeLabel: "Data Scientist",
    kicker: "Data Scientist · Credit risk",
    title: "Credit Default Risk: Explainable Scorecard & Decision Simulator",
    tagline: "From an 8% default probability to a points score, a reason, and a risk-and-money decision.",
    folder: "03-credit-risk-lab",
    thumb: "assets/ds1-risk-bands.png",
    thumbAlt: "Actual default rate and predicted PD across five risk bands",
    metrics: [
      { value: "0.781 AUC", label: "holdout AUC vs 0.763 logistic scorecard · KS 0.421", tone: "teal" },
      { value: "8.08% vs 8.07%", label: "mean predicted PD vs actual default on the holdout", tone: "teal" },
      { value: "48.1%", label: "of defaults come from the riskiest 15.4% of applicants", tone: "coral" }
    ],
    tags: ["LightGBM", "SHAP", "scikit-learn", "Calibration", "Scorecards", "Streamlit"],
    caseStudy: {
      problem: "A lender needs one defensible system that ranks applications by risk, outputs a real probability of default, explains every decision and prices the approval trade-off. Home Credit gives 307,511 applications with 8.07% defaults and prior bureau / previous-application history.",
      approach: [
        "Joined application_train (122 columns) with aggregated bureau (1.72M rows → 20 features) and previous_application (1.67M rows → 17 features); cleaned the DAYS_EMPLOYED sentinel and engineered <b>171 features</b> (affordability, stability, credit-score combinations).",
        "Benchmarked logistic regression against LightGBM with 5-fold CV and a stratified 20% holdout; calibrated PD with isotonic regression fitted only on out-of-fold predictions.",
        "Converted PD to a <b>600-point scorecard</b> (20 points per doubling of odds) with five risk bands, and explained predictions with TreeSHAP.",
        "Built a decision simulator: expected profit = (1 − PD) × margin − PD × LGD, break-even PD = margin / (margin + LGD), comparing expected vs realised profit.",
        "Shipped a 6-page Streamlit app with a live threshold / margin / LGD simulator and per-applicant SHAP explorer; 10 invariant tests."
      ],
      results: [
        "Holdout <b>AUC 0.781</b> vs 0.763 logistic baseline; <b>PR-AUC 0.272</b> against an 8.07% base rate (3.4×); KS 0.421; 5-fold CV 0.777 ± 0.001.",
        "Calibration holds: mean predicted PD <b>8.08% vs 8.07%</b> actual; band A 2.1% predicted / 2.1% actual; band E 40.3% / 41.7%.",
        "Bands D + E are <b>15.4% of applicants but 48.1% of defaults</b> (21.0% and 41.7% actual); A + B are 66.7% of applicants and 28.2% of defaults.",
        "At a 12% margin and 60% LGD, break-even is a <b>16.7% PD</b>. A 12% cut-off approves <b>79.5%</b> with a <b>4.43%</b> bad rate, earning 69.3× average principal per 1,000 applications; profit peaks at the 16.7% break-even (70.7×) and is flat between 8% and 16%.",
        "SHAP: the mean external credit score carries <b>15.3%</b> of total magnitude; then loan term, gender, employer type, bureau debt-to-credit."
      ],
      limits: "Home Credit is anonymised 2016–2018 data — profit is expressed as a share of loan principal with assumed margin and LGD. Only three of seven tables are used (behavioural tables excluded). Observational, not a policy experiment. Fairness is not audited: gender and education carry signal and need disparate-impact testing before real use.",
      figures: [
        { src: "assets/ds1-risk-bands.png", alt: "Risk band distribution and default rates", caption: "A five-band scorecard: predicted and actual default rates line up in every band" },
        { src: "assets/ds1-decision-curve.png", alt: "Approval vs risk trade-off and profit curve", caption: "Decision simulator: profit peaks at the 16.7% break-even PD and is flat between 8% and 16%" },
        { src: "assets/ds1-roc.png", alt: "ROC curves for logistic regression and LightGBM", caption: "LightGBM 0.781 AUC vs 0.763 logistic baseline" }
      ],
      note: "Stack: Python, pandas, scikit-learn, LightGBM, SHAP, Plotly, Streamlit · 10 invariant tests pass · raw data not committed."
    }
  },
  {
    id: "ds2",
    num: "04",
    type: "DS",
    typeLabel: "Data Scientist",
    kicker: "Data Scientist · Demand forecasting & inventory",
    title: "Demand Forecasting & Inventory Simulator",
    tagline: "How much will 1,115 stores sell next month — and how much stock should sit behind that forecast?",
    folder: "04-demand-forecasting-lab",
    thumb: "assets/ds2-overview.png",
    thumbAlt: "Two and a half years of daily sales per open store with backtest and forecast windows",
    metrics: [
      { value: "13.0%", label: "RMSPE across 3 rolling 6-week backtests — 42% below the naive baseline", tone: "teal" },
      { value: "12.2%", label: "RMSPE on the most recent 6-week window · 2,038-tree LightGBM", tone: "teal" },
      { value: "99.8% fill", label: "at 95% service level · 5.3 inventory days · 0.35% total cost of demand", tone: "coral" }
    ],
    tags: ["LightGBM", "Time-series CV", "pandas", "Plotly", "Streamlit", "Inventory"],
    caseStudy: {
      problem: "A 1,115-store retailer needs a six-week sales forecast per store and a stocking rule behind it. The forecast must use only what is known in advance — no sales lags — and be validated the way it will be used: train on the past, predict the future.",
      approach: [
        "Built <b>36 leakage-safe features</b>: calendar, promo and holiday flags, store metadata, and a store profile (mean/median sales, volatility, promo uplift, 90-day trend, day-of-week shape) computed only from sales <b>before</b> each forecast window.",
        "Validated with <b>three rolling-origin backtests</b> of 42 days each; early stopping on an inner 6-week window inside the training history, then refit on all pre-window data.",
        "Benchmarked against a naive store-mean × day-of-week baseline and a Ridge regression on the same features; LightGBM on log1p(Sales) won on every fold.",
        "Trained the final 2,038-tree model on all <b>844,338 open store-days</b> and forecast the 48-day test period for 856 stores (35,093 open store-days).",
        "Simulated a periodic-review order-up-to inventory policy (safety stock z × σ × √(R + L), holding cost vs lost margin) across all stores, live in Streamlit."
      ],
      results: [
        "Backtest <b>RMSPE 13.05% ± 1.04 pp</b> (14.51%, 12.39%, 12.24%) vs 22.43% naive and 22.41% Ridge — <b>42% lower error</b> than both.",
        "Most recent window: <b>RMSPE 12.24%</b> across all 1,115 stores, <b>12.33%</b> on the 856 test stores; WMAPE 8.38%, MAE 584.5, bias +1.87%.",
        "Promo days sell <b>+38.8%</b> more; mid-December peak days <b>+52%</b> (the December month averages ~+26%); store level is ~59% of model gain and promo 16.6%.",
        "Inventory at 95% service / 7-day lead / weekly review: <b>99.83% fill</b>, 0.48% stockout days, <b>5.3 days</b> of inventory, <b>0.35%</b> total cost of demand, 24.65% net contribution.",
        "The surprise: service level is cheap at store level (80% → 99.5% target moves holding cost 0.28% → 0.33% of demand); <b>lead time is the real lever</b> — 2 days need 4.1 days of stock, 14 days need 7.2."
      ],
      limits: "Public 2013–2015 data; no lags or external signals (weather, local events); the test horizon covers 856 of 1,115 stores; July over-forecast bias +1.87%; inventory is a stylised (R, S) model in sales-value units with assumed holding cost and margin — no minimum order quantities, shelf-life, capacity or supplier reliability.",
      figures: [
        { src: "assets/ds2-overview.png", alt: "Two and a half years of daily sales per open store", caption: "Strong seasonality: mid-December peaks and a summer dip — the model must learn the calendar" },
        { src: "assets/ds2-backtest.png", alt: "Backtest actual vs forecast and store error distribution", caption: "Last 6-week backtest: the LightGBM forecast tracks actual daily sales across all stores" },
        { src: "assets/ds2-inventory.png", alt: "Inventory service-level and lead-time trade-off", caption: "With an accurate forecast, service is cheap — lead time is what ties up cash" }
      ],
      note: "Stack: Python, pandas, LightGBM, scikit-learn, Plotly, Streamlit · 8 invariant tests pass · raw data not committed."
    }
  }
];

/* -------------------------------------------------------------------------- */
/* Helpers                                                                     */
/* -------------------------------------------------------------------------- */
const $ = (sel, ctx = document) => ctx.querySelector(sel);
const $$ = (sel, ctx = document) => Array.from(ctx.querySelectorAll(sel));

// Folder availability on GitHub: undefined = unknown, true = exists, false = not pushed yet.
const FOLDER_STATUS = {};

const CODE_PENDING_TEXT = "Code · publishing after portfolio review";

function replaceLinkWithPending(anchor) {
  const span = document.createElement("span");
  span.className = "soon";
  span.textContent = CODE_PENDING_TEXT;
  anchor.replaceWith(span);
}

async function verifyRepoFolders() {
  const cards = $$(".js-code-link");
  await Promise.all(cards.map(async (a) => {
    const id = a.dataset.id;
    const folder = a.dataset.folder;
    try {
      const res = await fetch(
        `https://api.github.com/repos/${SITE_CONFIG.githubUser}/${SITE_CONFIG.repo}/contents/${encodeURIComponent(folder)}?ref=${SITE_CONFIG.branch}`,
        { headers: { Accept: "application/vnd.github+json" } }
      );
      if (res.ok) {
        FOLDER_STATUS[id] = true;
        return;
      }
      if (res.status === 404) {
        FOLDER_STATUS[id] = false;
        replaceLinkWithPending(a);
      }
    } catch (err) {
      /* offline or rate-limited — keep the normal GitHub link */
    }
  }));
}

function repoUrl(path = "") {
  const base = `https://github.com/${SITE_CONFIG.githubUser}/${SITE_CONFIG.repo}`;
  return path ? `${base}/tree/${SITE_CONFIG.branch}/${path}` : base;
}

function projectLinks(p) {
  const live = SITE_CONFIG.live[p.id];
  const code = `<a class="btn btn--outline btn--sm js-code-link" data-id="${p.id}" data-folder="${p.folder}" href="${repoUrl(p.folder)}" target="_blank" rel="noopener noreferrer">Code &amp; README</a>`;
  // On cards, only show a live button once the dashboard is deployed (live URL configured).
  const liveBtn = live
    ? `<a class="btn btn--primary btn--sm" href="${live}" target="_blank" rel="noopener noreferrer">Live dashboard</a>`
    : "";
  return { code, liveBtn };
}

/* -------------------------------------------------------------------------- */
/* Project cards                                                               */
/* -------------------------------------------------------------------------- */
function metricHtml(m, extraClass = "") {
  const tone = m.tone === "coral" ? " is-coral" : m.tone === "teal" ? " is-teal" : "";
  return `<div class="metric ${extraClass}">
      <div class="metric__value${tone}">${m.value}</div>
      <div class="metric__label">${m.label}</div>
    </div>`;
}

function renderProjects() {
  const grid = $("#project-grid");
  if (!grid) return;
  grid.innerHTML = PROJECTS.map((p) => {
    const { code, liveBtn } = projectLinks(p);
    return `<article class="project-card reveal" data-type="${p.type.toLowerCase()}" data-id="${p.id}">
      <div class="project-card__media">
        <img src="${p.thumb}" alt="${p.thumbAlt}" loading="lazy" decoding="async" />
      </div>
      <div class="project-card__body">
        <div class="project-card__top">
          <span class="project-card__num">PROJECT ${p.num}</span>
          <span class="project-card__type ${p.type === "DA" ? "type--da" : "type--ds"}">${p.typeLabel}</span>
        </div>
        <div class="project-card__kicker">${p.kicker}</div>
        <h3>${p.title}</h3>
        <p class="project-card__tagline">${p.tagline}</p>
        <div class="metric-row">${p.metrics.map((m) => metricHtml(m)).join("")}</div>
        <div class="tag-row">${p.tags.map((t) => `<span class="tag">${t}</span>`).join("")}</div>
        <div class="project-card__foot">
          <div class="project-card__links">${code}${liveBtn}</div>
          <button class="card-cta" type="button" data-case="${p.id}">
            Case study
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"/></svg>
          </button>
        </div>
      </div>
    </article>`;
  }).join("");

  $$("[data-case]").forEach((btn) => btn.addEventListener("click", () => openCase(btn.dataset.case)));
}

/* -------------------------------------------------------------------------- */
/* Filters                                                                     */
/* -------------------------------------------------------------------------- */
function initFilters() {
  const buttons = $$(".filter-btn");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const filter = btn.dataset.filter;
      buttons.forEach((b) => {
        const active = b === btn;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-selected", String(active));
      });
      $$(".project-card").forEach((card) => {
        const show = filter === "all" || card.dataset.type === filter;
        card.classList.toggle("is-hidden", !show);
      });
    });
  });
}

/* -------------------------------------------------------------------------- */
/* Case study dialog                                                           */
/* -------------------------------------------------------------------------- */
const dialog = $("#case-dialog");
let lastFocus = null;

function openCase(id) {
  const p = PROJECTS.find((x) => x.id === id);
  if (!p || !dialog) return;
  const c = p.caseStudy;
  lastFocus = document.activeElement;

  $("#dialog-kicker").textContent = p.kicker;
  $("#dialog-title").textContent = p.title;
  $("#dialog-tagline").textContent = p.tagline;
  $("#dialog-metrics").innerHTML = p.metrics.map((m) => metricHtml(m)).join("");
  $("#dialog-problem").innerHTML = c.problem;
  $("#dialog-approach").innerHTML = c.approach.map((x) => `<li>${x}</li>`).join("");
  $("#dialog-results").innerHTML = c.results.map((x) => `<li>${x}</li>`).join("");
  $("#dialog-limits").innerHTML = c.limits;
  $("#dialog-figures").innerHTML = c.figures.map((f) => `<figure><img src="${f.src}" alt="${f.alt}" loading="lazy" /><figcaption>${f.caption}</figcaption></figure>`).join("");
  $("#dialog-note").textContent = c.note;

  const live = SITE_CONFIG.live[p.id];
  const codeBtn = FOLDER_STATUS[p.id] === false
    ? `<span class="soon">${CODE_PENDING_TEXT}</span>`
    : `<a class="btn btn--primary btn--sm" href="${repoUrl(p.folder)}" target="_blank" rel="noopener noreferrer">View code &amp; README on GitHub</a>`;
  const liveBtn = live
    ? `<a class="btn btn--soft btn--sm" href="${live}" target="_blank" rel="noopener noreferrer">Open live dashboard</a>`
    : `<span class="soon">Live dashboard · deploying after portfolio review</span>`;
  $("#dialog-links").innerHTML = `
    ${codeBtn}
    ${liveBtn}
    <span class="soon">${p.tags.join(" · ")}</span>`;

  if (typeof dialog.showModal === "function") {
    if (!dialog.open) dialog.showModal();
  } else {
    dialog.setAttribute("open", "");
  }
  document.body.style.overflow = "hidden";
  dialog.scrollTop = 0;
  const scrollBox = dialog.querySelector(".dialog__scroll");
  if (scrollBox) scrollBox.scrollTop = 0;
}

function closeCase() {
  if (!dialog) return;
  if (typeof dialog.close === "function") dialog.close();
  else dialog.removeAttribute("open");
  document.body.style.overflow = "";
  if (lastFocus && typeof lastFocus.focus === "function") lastFocus.focus();
}

function initDialog() {
  if (!dialog) return;
  $("#dialog-close").addEventListener("click", closeCase);
  dialog.addEventListener("click", (e) => {
    if (e.target === dialog) closeCase(); // click on backdrop
  });
  dialog.addEventListener("close", () => {
    document.body.style.overflow = "";
  });
  dialog.addEventListener("cancel", () => {
    document.body.style.overflow = "";
  });
}

/* -------------------------------------------------------------------------- */
/* Navigation: mobile menu, scroll state, scroll spy, reveal                   */
/* -------------------------------------------------------------------------- */
function initNav() {
  const nav = $("#nav");
  const toggle = $("#nav-toggle");
  const links = $("#nav-links");

  window.addEventListener("scroll", () => {
    nav.classList.toggle("is-scrolled", window.scrollY > 8);
  }, { passive: true });

  if (toggle && links) {
    toggle.addEventListener("click", () => {
      const open = links.classList.toggle("is-open");
      toggle.setAttribute("aria-expanded", String(open));
    });
    links.querySelectorAll("a").forEach((a) => a.addEventListener("click", () => {
      links.classList.remove("is-open");
      toggle.setAttribute("aria-expanded", "false");
    }));
  }

  // Scroll spy
  const navLinks = $$(".navlink");
  const sections = navLinks.map((a) => document.getElementById(a.getAttribute("href").slice(1))).filter(Boolean);
  if ("IntersectionObserver" in window && sections.length) {
    const spy = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          navLinks.forEach((a) => a.classList.toggle("is-active", a.getAttribute("href") === `#${entry.target.id}`));
        }
      });
    }, { rootMargin: "-45% 0px -50% 0px", threshold: 0 });
    sections.forEach((s) => spy.observe(s));
  }
}

function initReveal() {
  const els = $$(".reveal");
  if (!("IntersectionObserver" in window)) {
    els.forEach((el) => el.classList.add("is-visible"));
    return;
  }
  const io = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        entry.target.classList.add("is-visible");
        io.unobserve(entry.target);
      }
    });
  }, { rootMargin: "0px 0px -8% 0px", threshold: 0.05 });
  els.forEach((el) => io.observe(el));
}

/* -------------------------------------------------------------------------- */
/* Email copy                                                                  */
/* -------------------------------------------------------------------------- */
async function copyText(text) {
  if (navigator.clipboard && window.isSecureContext) {
    await navigator.clipboard.writeText(text);
    return true;
  }
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try { ok = document.execCommand("copy"); } catch (err) { ok = false; }
  document.body.removeChild(ta);
  return ok;
}

function initCopy() {
  const btn = $("#copy-email");
  const feedback = $("#copy-feedback");
  if (!btn) return;
  btn.addEventListener("click", async () => {
    const ok = await copyText(btn.dataset.email || SITE_CONFIG.email);
    if (feedback) {
      feedback.textContent = ok ? "Copied to clipboard: priyanshudubey8866@gmail.com" : "Could not copy — the email is priyanshudubey8866@gmail.com";
      window.setTimeout(() => { feedback.textContent = ""; }, 3200);
    }
  });
}

/* -------------------------------------------------------------------------- */
/* GitHub repo stats (dynamic, graceful fallback)                              */
/* -------------------------------------------------------------------------- */
async function loadRepoStats() {
  const strip = $("#repo-strip");
  if (!strip) return;
  const api = `https://api.github.com/repos/${SITE_CONFIG.githubUser}/${SITE_CONFIG.repo}`;
  try {
    const res = await fetch(api, { headers: { Accept: "application/vnd.github+json" } });
    if (!res.ok) return;
    const d = await res.json();
    const updated = d.pushed_at ? new Date(d.pushed_at) : null;
    const when = updated ? updated.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" }) : "";
    const parts = [
      d.private ? "private repository" : "public repository",
      when ? `last updated ${when}` : "",
      d.language ? d.language : "",
      Number.isFinite(d.stargazers_count) && d.stargazers_count > 0 ? `${d.stargazers_count} stars` : ""
    ].filter(Boolean);
    strip.innerHTML = `<span class="repo-dot" aria-hidden="true"></span>
      <span>Live from GitHub:</span>
      <a href="${d.html_url}" target="_blank" rel="noopener noreferrer"><code>${d.full_name}</code></a>
      <span>· ${parts.join(" · ")}</span>`;
  } catch (err) {
    /* offline or rate-limited — static fallback text stays in place */
  }
}

/* -------------------------------------------------------------------------- */
/* Init                                                                        */
/* -------------------------------------------------------------------------- */
function initConfigLinks() {
  const gh = `https://github.com/${SITE_CONFIG.githubUser}`;
  $$("[data-github]").forEach((a) => { a.href = gh; });
  const year = $("#year");
  if (year) year.textContent = String(new Date().getFullYear());
  const repoName = $("#repo-name");
  if (repoName) repoName.textContent = `${SITE_CONFIG.githubUser}/${SITE_CONFIG.repo}`;
}

// Enable scroll-reveal animations only when JS is running (content stays visible without JS).
document.documentElement.classList.add("js-reveal");

document.addEventListener("DOMContentLoaded", () => {
  initConfigLinks();
  renderProjects();
  verifyRepoFolders();
  initFilters();
  initDialog();
  initNav();
  initReveal();
  initCopy();
  loadRepoStats();
});
