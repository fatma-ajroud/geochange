// The before and after slider of the hero. The range input does the work, so the keyboard does too.

export function initSwipe() {
  const frame = document.getElementById("swipe");
  const range = document.getElementById("swipe-range");
  if (!frame || !range) return;
  const set = () => frame.style.setProperty("--pos", `${range.value}%`);
  range.addEventListener("input", set);
  set();
}
