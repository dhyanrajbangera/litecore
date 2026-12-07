# Litecore website

This site is static HTML, CSS, and JavaScript. It has no build step, package manager, or required server runtime. index.html is the landing page, docs.html is the developer guide, motion.html is the interactive 31-effect Motion Lab, and motion-deck.html is its full-screen slide experience. spatial.js renders the interactive tensor scene and adds pointer-responsive depth across the site, while spatial.css keeps the effect lightweight and reduced-motion aware.

## Preview locally

Open index.html directly, or serve the repository root with any static file server and visit /site/. For example:

    python -m http.server 8000

## Publish

Upload the site directory to any static host, keeping the HTML, CSS, JavaScript, favicon.svg, robots.txt, and sitemap.xml files together. On a host that supports subdirectory publishing, set the publish directory to site.

The repository includes a GitHub Actions workflow at .github/workflows/pages.yml that publishes this directory on pushes to main. In the repository settings, open Pages and set the publishing source to GitHub Actions. The workflow then serves the site at https://dhyanrajbangera.github.io/litecore/. The site uses relative asset paths and works at this repository subpath.

## Accessibility and browser support

The layout adapts to narrow screens and keyboard use. It includes semantic landmarks, a skip link, visible focus styles, labeled navigation, Escape-to-close mobile navigation, reduced-motion handling, and system fonts. The copy button requires the Clipboard API; if the browser blocks clipboard access, the commands remain visible to copy manually.

The homepage uses Google's Identity Services for the optional profile display. Add https://dhyanrajbangera.github.io as an authorized JavaScript origin for the supplied web client ID. This static integration only displays the returned name and email for the current page visit; it does not create a server session, store the ID token, or protect account data.
