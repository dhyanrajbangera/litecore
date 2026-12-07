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
    const original = button.textContent;
    try {
      await navigator.clipboard.writeText(button.dataset.copy);
      button.textContent = "Copied";
      button.setAttribute("aria-label", "Build commands copied");
      window.setTimeout(() => {
        button.textContent = original;
        button.setAttribute("aria-label", "Copy build commands");
      }, 1800);
    } catch {
      button.textContent = "Copy unavailable";
      window.setTimeout(() => { button.textContent = original; }, 1800);
    }
  });
});

const year = document.querySelector("#year");
if (year) year.textContent = String(new Date().getFullYear());
