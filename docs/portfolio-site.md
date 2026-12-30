# Portfolio site — Priyanshu Dubey

A hand-built static site (HTML + CSS + vanilla JS, no build step, no dependencies) presenting the four portfolio projects.

## View locally

```bash
cd portfolio-site
python3 -m http.server 8080
# open http://localhost:8080
```

Or just open `index.html` in a browser.

## What's inside

```
(repository root)
├── index.html      # hero, projects section, skills, approach, about, contact, case-study dialog
├── styles.css      # design system shared with the project dashboards (navy / teal / aqua / amber / coral)
├── script.js       # project data, filters, case-study modal, GitHub API live stats, copy-email, scroll spy
└── assets/         # 12 PNG figures copied from the four project outputs
```

## Dynamic features

- **Projects are data-driven** — everything is rendered from the `PROJECTS` array in `script.js`.
- **Filters** — All / Data Analyst / Data Scientist.
- **Case-study dialog** — problem, approach, results, honest limits, evidence figures and links for every project.
- **Live GitHub strip** — fetches repo metadata from the GitHub API (`SITE_CONFIG.githubUser` / `repo`) and falls back gracefully when offline.
- **Copy email** button, scroll spy navigation, reveal-on-scroll (content stays visible if JS is off), mobile menu.

## Deploy (GitHub Pages)

The site is already served from the repository root (`index.html`, `styles.css`, `script.js`, `assets/`):

1. Repository `priyanshuuu-86/priyanshu-dubey-portfolio` → Settings → Pages → Deploy from branch `main` → `/ (root)`.
2. Site appears at `https://priyanshuuu-86.github.io/priyanshu-dubey-portfolio/`.

## Add live dashboard links

Deploy each Streamlit app, then paste its URL into `SITE_CONFIG.live` in `script.js`:

```js
live: {
  da1: "https://<app>.streamlit.app",
  da2: "https://<app>.streamlit.app",
  ds1: "https://<app>.streamlit.app",
  ds2: "https://<app>.streamlit.app"
}
```

Buttons appear automatically once a URL is present.

## Update the GitHub link target

If the repository name changes, edit `SITE_CONFIG.githubUser`, `SITE_CONFIG.repo` and `SITE_CONFIG.branch` at the top of `script.js`; all project "Code & README" links and the GitHub strip follow automatically.

## Accuracy note

Every metric shown on the site comes from the committed `outputs/metrics.json` / `outputs/tables/` of the corresponding project. No numbers are invented; the "honest limits" section of each case study states what the analysis cannot claim.
