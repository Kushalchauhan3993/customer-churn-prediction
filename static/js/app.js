/**
 * app.js — ChurnGuard AI frontend logic
 */

/* ── Form loading state ──────────────────────────────── */
const form = document.getElementById('predictionForm');
if (form) {
  form.addEventListener('submit', function (e) {
    const btn = form.querySelector('.btn-predict');
    if (btn) {
      btn.disabled = true;
      btn.querySelector('.btn-text').textContent = 'Analysing…';
      btn.querySelector('.btn-icon').textContent  = '⟳';
      btn.querySelector('.btn-icon').style.animation = 'spin 1s linear infinite';
    }
  });
}

/* ── Auto-calculate TotalCharges ────────────────────── */
const tenureInput  = document.querySelector('input[name="tenure"]');
const monthlyInput = document.querySelector('input[name="MonthlyCharges"]');
const totalInput   = document.querySelector('input[name="TotalCharges"]');

function recalcTotal () {
  if (!tenureInput || !monthlyInput || !totalInput) return;
  const t = parseFloat(tenureInput.value) || 0;
  const m = parseFloat(monthlyInput.value) || 0;
  if (t > 0 && m > 0) {
    totalInput.value = (t * m).toFixed(2);
  }
}

if (tenureInput)  tenureInput.addEventListener('input', recalcTotal);
if (monthlyInput) monthlyInput.addEventListener('input', recalcTotal);

/* ── Internet addon toggle ───────────────────────────── */
function toggleInternetAddons() {
  const val     = document.getElementById('internetService')?.value;
  const noInternet = val === 'No';
  const addonSelects = [
    'OnlineSecurity','OnlineBackup','DeviceProtection',
    'TechSupport','StreamingTV','StreamingMovies'
  ];
  addonSelects.forEach(name => {
    const sel = document.querySelector(`select[name="${name}"]`);
    if (!sel) return;
    if (noInternet) {
      sel.value = 'No internet service';
      sel.disabled = true;
      sel.closest('.field').style.opacity = '.45';
    } else {
      sel.disabled = false;
      sel.closest('.field').style.opacity = '1';
      if (sel.value === 'No internet service') sel.value = 'No';
    }
  });
}
// Run on load
document.addEventListener('DOMContentLoaded', toggleInternetAddons);

/* ── Result page: animate ring on load ──────────────── */
document.addEventListener('DOMContentLoaded', () => {
  const fill = document.querySelector('.ring-fill');
  if (fill) {
    const target = fill.getAttribute('stroke-dasharray');
    fill.setAttribute('stroke-dasharray', '0 327');
    setTimeout(() => {
      fill.style.transition = 'stroke-dasharray 1.2s cubic-bezier(.4,0,.2,1)';
      fill.setAttribute('stroke-dasharray', target);
    }, 300);
  }

  // Animate metric values counting up
  document.querySelectorAll('.metric-val').forEach(el => {
    const text = el.textContent.trim();
    const numMatch = text.match(/([\d.]+)/);
    if (!numMatch) return;
    const end   = parseFloat(numMatch[1]);
    const isPercent = text.includes('%');
    const isRisk    = ['Low','Medium','High','Critical'].includes(text);
    if (isRisk || end === 0) return;

    let start = 0;
    const duration = 800;
    const step = (timestamp) => {
      if (!step.start) step.start = timestamp;
      const progress = Math.min((timestamp - step.start) / duration, 1);
      const val = start + (end - start) * easeOut(progress);
      el.textContent = isPercent
        ? val.toFixed(1) + '%'
        : val.toFixed(text.includes('.') ? 1 : 0) + (isPercent ? '%' : '');
      if (progress < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  });
});

function easeOut(t) { return 1 - (1 - t) ** 3; }
