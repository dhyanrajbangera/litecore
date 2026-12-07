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
  document.documentElement.classList.add("motion-scroll-ready");
  const effectObserver = new IntersectionObserver((entries, observer) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        entry.target.classList.add("is-in-view");
        entry.target.classList.add("has-entered");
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

const deck = document.querySelector("#effects");
const deckToggle = document.querySelector("[data-deck-toggle]");
const deckNavigation = document.querySelector(".deck-navigation");
const deckPosition = document.querySelector("[data-deck-position]");
const deckPrevious = document.querySelector("[data-deck-prev]");
const deckNext = document.querySelector("[data-deck-next]");
const progressBar = document.querySelector("#scroll-progress-bar");
let deckIndex = 0;
let scrollFrame = 0;

function visibleCards() {
  return effectCards.filter((card) => !card.hidden);
}

function goToDeckCard(index) {
  const cards = visibleCards();
  if (!cards.length) return;
  deckIndex = Math.max(0, Math.min(index, cards.length - 1));
  cards[deckIndex].scrollIntoView({ behavior: motionReduced ? "auto" : "smooth", block: "center" });
  updateDeckStatus(cards[deckIndex]);
}

function updateDeckStatus(preferredCard) {
  const cards = visibleCards();
  if (!cards.length) return;
  const center = window.innerHeight * 0.52;
  const card = preferredCard || cards.reduce((nearest, candidate) => {
    const distance = Math.abs(candidate.getBoundingClientRect().top + candidate.offsetHeight / 2 - center);
    return distance < nearest.distance ? { element: candidate, distance } : nearest;
  }, { element: cards[0], distance: Infinity }).element;
  deckIndex = Math.max(0, cards.indexOf(card));
  const positionLabel = String(deckIndex + 1).padStart(2, "0") + " / " + String(cards.length).padStart(2, "0");
  if (deckPosition && deckPosition.dataset.position !== positionLabel) {
    deckPosition.innerHTML = String(deckIndex + 1).padStart(2, "0") + " <i>/</i> " + String(cards.length).padStart(2, "0");
    deckPosition.dataset.position = positionLabel;
  }
  if (deckPrevious) deckPrevious.disabled = deckIndex === 0;
  if (deckNext) deckNext.disabled = deckIndex === cards.length - 1;
}

if (deck && deckNavigation) {
  deckToggle?.addEventListener("click", () => {
    const active = deckToggle.getAttribute("aria-pressed") !== "true";
    deckToggle.setAttribute("aria-pressed", String(active));
    deckToggle.innerHTML = active ? '<span aria-hidden="true">×</span> Exit focus mode' : '<span aria-hidden="true">◫</span> Enter focus mode';
    deckNavigation.hidden = !active;
    deck.classList.toggle("is-deck", active);
    document.body.classList.toggle("motion-deck-active", active);
    updateDeckStatus();
    if (active) goToDeckCard(deckIndex);
  });
  deckPrevious?.addEventListener("click", () => goToDeckCard(deckIndex - 1));
  deckNext?.addEventListener("click", () => goToDeckCard(deckIndex + 1));
  document.addEventListener("keydown", (event) => {
    if (!deck.classList.contains("is-deck") || /INPUT|TEXTAREA|SELECT|BUTTON/.test(document.activeElement?.tagName || "")) return;
    if (event.key === "ArrowDown" || event.key === "ArrowRight" || event.key === "PageDown") {
      event.preventDefault();
      goToDeckCard(deckIndex + 1);
    } else if (event.key === "ArrowUp" || event.key === "ArrowLeft" || event.key === "PageUp") {
      event.preventDefault();
      goToDeckCard(deckIndex - 1);
    }
  });
}

function updateScrollExperience() {
  scrollFrame = 0;
  const scrollable = document.documentElement.scrollHeight - window.innerHeight;
  if (progressBar) progressBar.style.transform = "scaleX(" + (scrollable > 0 ? window.scrollY / scrollable : 0) + ")";
  if (deck?.classList.contains("is-deck")) updateDeckStatus();
  effectCards.forEach((card) => {
    if (card.hidden) return;
    const bounds = card.getBoundingClientRect();
    if (bounds.bottom > 0 && bounds.top < window.innerHeight) {
      const offset = (bounds.top + bounds.height / 2 - window.innerHeight / 2) / window.innerHeight;
      card.style.setProperty("--scroll-offset", (Math.max(-1, Math.min(1, offset)) * -8).toFixed(1) + "px");
    }
  });
}

window.addEventListener("scroll", () => {
  if (!scrollFrame) scrollFrame = window.requestAnimationFrame(updateScrollExperience);
}, { passive: true });
window.addEventListener("resize", updateScrollExperience, { passive: true });
filterButtons.forEach((button) => button.addEventListener("click", () => {
  window.requestAnimationFrame(() => {
    deckIndex = 0;
    updateDeckStatus(visibleCards()[0]);
    updateScrollExperience();
  });
}));

if (!motionReduced && window.matchMedia("(pointer: fine)").matches) {
  document.documentElement.classList.add("motion-pointer-ready");
  effectCards.forEach((card) => {
    card.addEventListener("pointermove", (event) => {
      const bounds = card.getBoundingClientRect();
      const x = (event.clientX - bounds.left) / bounds.width;
      const y = (event.clientY - bounds.top) / bounds.height;
      card.style.setProperty("--spot-x", (x * 100).toFixed(1) + "%");
      card.style.setProperty("--spot-y", (y * 100).toFixed(1) + "%");
      card.style.setProperty("--tilt-x", ((x - 0.5) * 3.5).toFixed(2) + "deg");
      card.style.setProperty("--tilt-y", ((0.5 - y) * 3.5).toFixed(2) + "deg");
    });
    card.addEventListener("pointerleave", () => {
      card.style.setProperty("--tilt-x", "0deg");
      card.style.setProperty("--tilt-y", "0deg");
    });
  });
}

updateScrollExperience();
