# Portfolio review guide — before anything goes public

The portfolio site is built and ready for your review. Nothing has been pushed to GitHub, deployed to Streamlit Cloud, posted on LinkedIn, or added to your resume yet — that happens only after you approve.

## 1 · Open the portfolio

The site is running locally:

**http://localhost:8080**

(If the server has stopped: `cd priyanshu-data-portfolio/portfolio-site && python3 -m http.server 8080`, or open `index.html` directly in a browser.)

Also inside the OpenCode in-app browser: the tab titled **"Priyanshu Dubey — Data Analyst & Data Scientist"**.

## 2 · What to check

- **Hero** — positioning: *Data Analyst & Data Scientist*, availability "mid-Feb 2027", four headline numbers.
- **Projects** — filter All / Data Analyst / Data Scientist, then open **Case study** on each card:
  - 01 Revenue-at-Risk & Customer Retention Control Tower (Data Analyst)
  - 02 E-commerce Fulfilment & Customer Experience Control Tower (Data Analyst)
  - 03 Credit Default Risk: Explainable Scorecard & Decision Simulator (Data Scientist)
  - 04 Demand Forecasting & Inventory Simulator (Data Scientist)
  Each case study has the problem, what I built, the results, honest limits, evidence figures and links.
- **Skills**, **Approach**, **About** (job title = Operational Analyst at HDB Financial Services, merchant acquiring; availability), **Contact** (copy email button works).
- **Buttons that are placeholders until deployment**:
  - "Code & README" links point to `github.com/priyanshuuu-86/priyanshu-dubey-portfolio/tree/main/<project-folder>` — they will work after the repo is pushed (the repo already exists; to be updated after your approval).
  - Live dashboard buttons appear automatically once each Streamlit app URL is added to `SITE_CONFIG.live` in `script.js`.

## 3 · After you approve

1. Push the four projects + `portfolio-site` to `priyanshuuu-86/priyanshu-dubey-portfolio` (from the Chrome "Data Scientist" account) and enable GitHub Pages.
2. Deploy the four Streamlit dashboards on Streamlit Community Cloud and paste their URLs into `script.js`.
3. Update LinkedIn profile (copy in `docs/linkedin-profile-rewrite.md`) and add the portfolio to Featured.
4. Only then: a LinkedIn showcase post and the resume refresh.

## Files

- `index.html`, `styles.css`, `script.js`, `assets/`, `README.md`
- `docs/linkedin-profile-rewrite.md` — copy-paste ready LinkedIn content
- Project folders `01-…` to `04-…` — code, SQL, dashboards, outputs, teach packs, tests
