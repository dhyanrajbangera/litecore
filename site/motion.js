const effectCards = Array.from(document.querySelectorAll(".effect-card"));
const filterButtons = Array.from(document.querySelectorAll("[data-filter]"));
const motionCount = document.querySelector("#motion-count");

filterButtons.forEach((button) => {
  button.addEventListener("click", () => {
    const selected = button.dataset.filter;
    filterButtons.forEach((item) => item.setAttribute("aria-pressed", String(item === button)));
    let visible = 0;
    effectCards.forEach((card) => {
      const matches = selected === "all" || card.dataset.category === selected;
      card.hidden = !matches;
      if (matches) visible += 1;
    });
    if (motionCount) motionCount.textContent = selected === "all"
      ? "Showing all 31 experiments"
      : "Showing " + visible + " " + (visible === 1 ? "experiment" : "experiments");
  });
});

const motionReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
if ("IntersectionObserver" in window && !motionReduced) {
  const effectObserver = new IntersectionObserver((entries, observer) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        entry.target.classList.add("is-in-view");
      } else {
        entry.target.classList.remove("is-in-view");
      }
    });
  }, { threshold: 0.12, rootMargin: "0px 0px -4% 0px" });
  effectCards.forEach((card) => effectObserver.observe(card));

  document.querySelectorAll(".art-story").forEach((story) => {
    const stepObserver = new IntersectionObserver((entries) => {
      entries.forEach((entry) => entry.target.classList.toggle("is-active", entry.isIntersecting));
    }, { root: story, threshold: 0.55 });
    story.querySelectorAll(".story-step").forEach((step) => stepObserver.observe(step));
  });
}

if (!motionReduced && window.matchMedia("(pointer: fine)").matches) {
  document.querySelectorAll("[data-tilt]").forEach((card) => {
    const art = card.querySelector(".art-faux3d");
    card.addEventListener("pointermove", (event) => {
      const bounds = card.getBoundingClientRect();
      const x = (event.clientX - bounds.left) / bounds.width - 0.5;
      const y = (event.clientY - bounds.top) / bounds.height - 0.5;
      art?.style.setProperty("--depth-x", (x * 14).toFixed(1) + "px");
      art?.style.setProperty("--depth-y", (y * 10).toFixed(1) + "px");
      art?.style.setProperty("--depth-turn", (x * 5).toFixed(2) + "deg");
    });
    card.addEventListener("pointerleave", () => {
      art?.style.setProperty("--depth-x", "0px");
      art?.style.setProperty("--depth-y", "0px");
      art?.style.setProperty("--depth-turn", "0deg");
    });
  });
}

document.querySelectorAll(".toggle-control input").forEach((input) => {
  const stateLabel = input.closest(".toggle-control")?.querySelector(".toggle-state");
  input.addEventListener("change", () => {
    if (stateLabel) stateLabel.textContent = input.checked ? "ON" : "OFF";
  });
});

document.querySelectorAll("[data-transition-demo]").forEach((button) => {
  button.addEventListener("click", () => {
    const art = button.closest(".art-transition");
    if (!art || art.classList.contains("is-transitioning")) return;
    art.classList.add("is-transitioning");
    button.setAttribute("aria-pressed", "true");
    window.setTimeout(() => {
      art.classList.remove("is-transitioning");
      button.setAttribute("aria-pressed", "false");
    }, motionReduced ? 50 : 650);
  });
});

document.querySelectorAll("[data-flipbook]").forEach((button) => {
  button.addEventListener("click", () => {
    const art = button.closest(".art-flipbook");
    const topPage = art?.querySelector(".page-top");
    const underPage = art?.querySelector(".page-under");
    if (!art || !topPage || !underPage || art.classList.contains("is-flipping")) return;
    art.classList.add("is-flipping");
    button.disabled = true;
    const swapPages = () => {
      const topHTML = topPage.innerHTML;
      topPage.innerHTML = underPage.innerHTML;
      underPage.innerHTML = topHTML;
      art.classList.remove("is-flipping");
      button.disabled = false;
      const next = topPage.querySelector("span")?.textContent === "01" ? "02" : "01";
      button.setAttribute("aria-label", "Turn to flipbook page " + next);
    };
    if (motionReduced) swapPages();
    else topPage.addEventListener("animationend", swapPages, { once: true });
  });
});
