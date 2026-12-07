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

const googleButtonHost = document.querySelector("#google-button-host");
const googleScript = document.querySelector("#google-identity-script");
const googleStatus = document.querySelector("#google-status");
const googleProfile = document.querySelector("#google-profile");
const profileName = document.querySelector("#profile-name");
const profileEmail = document.querySelector("#profile-email");
const profileInitial = document.querySelector("#profile-initial");
const clearProfileButton = document.querySelector("#clear-profile");
const googleClientId = "225651964687-sbtt4cofgr24dl0bpkbejj1knu45prbl.apps.googleusercontent.com";
let googleButtonReady = false;

function decodeGoogleCredential(credential) {
  const encoded = credential.split(".")[1].replace(/-/g, "+").replace(/_/g, "/");
  const padded = encoded + "=".repeat((4 - (encoded.length % 4)) % 4);
  const bytes = Uint8Array.from(atob(padded), (character) => character.charCodeAt(0));
  return JSON.parse(new TextDecoder().decode(bytes));
}

function handleGoogleCredential(response) {
  try {
    const claims = decodeGoogleCredential(response.credential);
    const name = typeof claims.name === "string" ? claims.name : "Google profile";
    const email = typeof claims.email === "string" ? claims.email : "";
    profileName.textContent = name;
    profileEmail.textContent = email;
    profileInitial.textContent = Array.from(name.trim())[0]?.toUpperCase() || "G";
    googleProfile.hidden = false;
    googleButtonHost.hidden = true;
    googleStatus.textContent = "Google profile shown for this visit. Nothing was saved.";
  } catch {
    googleStatus.textContent = "Google returned a profile that this page could not read. Please try again.";
  }
}

function initializeGoogleSignIn() {
  if (googleButtonReady || !window.google?.accounts?.id || !googleButtonHost) return;
  try {
    window.google.accounts.id.initialize({
      client_id: googleClientId,
      callback: handleGoogleCredential,
      auto_select: false
    });
    window.google.accounts.id.renderButton(googleButtonHost, {
      type: "standard",
      theme: "outline",
      size: "large",
      text: "signin_with",
      shape: "rectangular",
      logo_alignment: "left",
      width: 280
    });
    googleButtonReady = true;
    googleStatus.textContent = "Sign in with Google to display your profile for this visit.";
  } catch {
    googleStatus.textContent = "Google sign-in is unavailable. Check that this site is an authorized origin for the client ID.";
  }
}

if (googleButtonHost) {
  if (window.google?.accounts?.id) initializeGoogleSignIn();
  else if (googleScript) {
    googleScript.addEventListener("load", initializeGoogleSignIn, { once: true });
    googleScript.addEventListener("error", () => {
      googleStatus.textContent = "Google sign-in could not load. Check your connection and the authorized site origin.";
    }, { once: true });
  }
}

clearProfileButton?.addEventListener("click", () => {
  window.google?.accounts?.id?.disableAutoSelect?.();
  googleProfile.hidden = true;
  googleButtonHost.hidden = false;
  googleStatus.textContent = "Profile cleared from this page.";
});

const year = document.querySelector("#year");
if (year) year.textContent = String(new Date().getFullYear());

const progressBar = document.querySelector("#scroll-progress-bar");
let progressTicking = false;

function updateScrollProgress() {
  const scrollable = document.documentElement.scrollHeight - window.innerHeight;
  const progress = scrollable > 0 ? window.scrollY / scrollable : 0;
  progressBar?.style.setProperty("transform", "scaleX(" + Math.min(Math.max(progress, 0), 1) + ")");
  progressTicking = false;
}

window.addEventListener("scroll", () => {
  if (!progressTicking) {
    window.requestAnimationFrame(updateScrollProgress);
    progressTicking = true;
  }
}, { passive: true });
window.addEventListener("resize", updateScrollProgress, { passive: true });
updateScrollProgress();

const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const signInSection = document.querySelector("#signin");
const signInWidget = document.querySelector(".profile-widget");
if (!reducedMotion && window.matchMedia("(pointer: fine)").matches && signInSection && signInWidget) {
  signInSection.addEventListener("pointermove", (event) => {
    const bounds = signInSection.getBoundingClientRect();
    const x = (event.clientX - bounds.left) / bounds.width;
    const y = (event.clientY - bounds.top) / bounds.height;
    const inverseX = 1 - Math.min(Math.max(x, 0), 1);
    const inverseY = 1 - Math.min(Math.max(y, 0), 1);
    signInSection.style.setProperty("--signin-light-x", (inverseX * 100).toFixed(1) + "%");
    signInSection.style.setProperty("--signin-light-y", (inverseY * 100).toFixed(1) + "%");
    signInWidget.style.setProperty("--signin-tilt-y", ((0.5 - x) * 7).toFixed(2) + "deg");
    signInWidget.style.setProperty("--signin-tilt-x", ((y - 0.5) * 6).toFixed(2) + "deg");
    signInWidget.style.setProperty("--signin-shift-x", ((0.5 - x) * 5).toFixed(1) + "px");
    signInWidget.style.setProperty("--signin-shift-y", ((0.5 - y) * 4).toFixed(1) + "px");
  });
  signInSection.addEventListener("pointerleave", () => {
    signInSection.style.setProperty("--signin-light-x", "50%");
    signInSection.style.setProperty("--signin-light-y", "50%");
    signInWidget.style.setProperty("--signin-tilt-y", "0deg");
    signInWidget.style.setProperty("--signin-tilt-x", "0deg");
    signInWidget.style.setProperty("--signin-shift-x", "0px");
    signInWidget.style.setProperty("--signin-shift-y", "0px");
  });
}
const heroVisual = document.querySelector(".hero-visual");
const computeCard = document.querySelector(".compute-card");
if (!reducedMotion && window.matchMedia("(pointer: fine)").matches && heroVisual && computeCard) {
  heroVisual.addEventListener("pointermove", (event) => {
    const bounds = heroVisual.getBoundingClientRect();
    const x = (event.clientX - bounds.left) / bounds.width;
    const y = (event.clientY - bounds.top) / bounds.height;
    computeCard.style.setProperty("--tilt-y", (x * 10 - 5).toFixed(2) + "deg");
    computeCard.style.setProperty("--tilt-x", (2 - y * 4).toFixed(2) + "deg");
    computeCard.style.setProperty("--pointer-x", (x * 100).toFixed(1) + "%");
    computeCard.style.setProperty("--pointer-y", (y * 100).toFixed(1) + "%");
  });
  heroVisual.addEventListener("pointerleave", () => {
    computeCard.style.setProperty("--tilt-y", "-5deg");
    computeCard.style.setProperty("--tilt-x", "2deg");
    computeCard.style.setProperty("--pointer-x", "50%");
    computeCard.style.setProperty("--pointer-y", "0%");
  });
}
if (!reducedMotion && "IntersectionObserver" in window) {
  const revealTargets = document.querySelectorAll(
    ".hero-copy, .hero-visual, .capability-strip, .section-heading, .feature-card, " +
    ".support-table, .architecture-copy, .stack-diagram, .install-panel, .code-panel, " +
    ".profile-inner, .closing-cta, .docs-hero, .docs-toc, .docs-section, .orcid-card"
  );
  document.documentElement.classList.add("has-reveal");
  const revealObserver = new IntersectionObserver((entries, observer) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        entry.target.classList.add("is-visible");
        observer.unobserve(entry.target);
      }
    });
  }, { threshold: 0.12, rootMargin: "0px 0px -5% 0px" });
  revealTargets.forEach((element, index) => {
    element.classList.add("will-reveal");
    element.style.transitionDelay = (Math.min(index % 4, 3) * 65) + "ms";
    revealObserver.observe(element);
  });
}

const sectionLinks = Array.from(document.querySelectorAll(".primary-nav a[href^='#']"));
if ("IntersectionObserver" in window && sectionLinks.length) {
  const sectionObserver = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (!entry.isIntersecting) return;
      const current = "#" + entry.target.id;
      sectionLinks.forEach((link) => {
        if (link.getAttribute("href") === current) link.setAttribute("aria-current", "location");
        else link.removeAttribute("aria-current");
      });
    });
  }, { rootMargin: "-30% 0px -60% 0px" });
  sectionLinks.forEach((link) => {
    const section = document.querySelector(link.getAttribute("href"));
    if (section) sectionObserver.observe(section);
  });
}
