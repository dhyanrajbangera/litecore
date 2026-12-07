const menuButton = document.querySelector(".menu-toggle");
const nav = document.querySelector("#primary-nav");

menuButton?.addEventListener("click", () => {
  const expanded = menuButton.getAttribute("aria-expanded") === "true";
  menuButton.setAttribute("aria-expanded", String(!expanded));
  nav?.classList.toggle("is-open", !expanded);
});

nav?.querySelectorAll("a").forEach((link) => {
  link.addEventListener("click", () => {
    menuButton?.setAttribute("aria-expanded", "false");
    nav.classList.remove("is-open");
  });
});

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && menuButton?.getAttribute("aria-expanded") === "true") {
    menuButton.setAttribute("aria-expanded", "false");
    nav?.classList.remove("is-open");
    menuButton.focus();
  }
});

document.querySelectorAll("[data-copy]").forEach((button) => {
  button.addEventListener("click", async () => {
    const originalText = button.textContent;
    const originalLabel = button.getAttribute("aria-label");
    const copyLabel = button.dataset.copyLabel || originalLabel?.replace(/^Copy /, "") || "Text";
    const status = document.querySelector("#copy-status");
    try {
      await navigator.clipboard.writeText(button.dataset.copy);
      button.textContent = "Copied";
      button.setAttribute("aria-label", copyLabel + " copied");
      if (status) status.textContent = copyLabel + " copied to clipboard.";
      window.setTimeout(() => {
        button.textContent = originalText;
        if (originalLabel) button.setAttribute("aria-label", originalLabel);
        if (status) status.textContent = "";
      }, 1800);
    } catch {
      button.textContent = "Copy unavailable";
      if (status) status.textContent = "Clipboard access is unavailable. Select and copy the visible text instead.";
      window.setTimeout(() => {
        button.textContent = originalText;
        if (originalLabel) button.setAttribute("aria-label", originalLabel);
        if (status) status.textContent = "";
      }, 2500);
    }
  });
});

const year = document.querySelector("#year");
if (year) year.textContent = String(new Date().getFullYear());
