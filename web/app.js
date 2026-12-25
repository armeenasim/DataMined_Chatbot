const $ = s => document.querySelector(s);
const el = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };
const session = Math.random().toString(36).slice(2);
const rs = n => 'Rs ' + Number(n).toLocaleString('en-PK');
const api = async (url, body) => {
  const r = await fetch(url, body && { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error(r.status);
  return r.json();
};
const OFFLINE = 'Cannot connect to server. Is uvicorn running in the terminal?';

// ---------- cart
let count = 0;
function showCart(c) {
  const n = c.items.reduce((a, i) => a + i.qty, 0);
  if (n > count) {
    dispatchEvent(new Event('food:added'));
    const b = $('#count'); b.classList.remove('bump'); void b.offsetWidth; b.classList.add('bump');
  }
  count = n; $('#count').textContent = n; $('#total').textContent = rs(c.total);
  $('#cart').replaceChildren(...(c.items.length ? c.items.map(i => el('li', {},
    el('span', { textContent: `${i.qty} x ${i.name} (${i.brand})` }),
    el('span', {}, el('button', { textContent: '−', ariaLabel: 'Remove one ' + i.name, onclick: () => change(i, -1) }), ' ',
      el('button', { textContent: '+', ariaLabel: 'Add one ' + i.name, onclick: () => change(i, 1) })))) :
    [el('li', { textContent: 'Cart is empty. Add something from the menu.' })]));
}
async function change(item, delta, from) {
  try { showCart(await api('/cart', { session, brand: item.brand, name: item.name, delta })); }
  catch { return say(OFFLINE, 'bot'); }
  if (from && delta > 0 && !matchMedia('(prefers-reduced-motion: reduce)').matches) {
    const a = from.getBoundingClientRect(), b = $('#cartBtn').getBoundingClientRect();
    const d = el('div', { className: 'fly' }); document.body.append(d);
    d.animate([{ transform: `translate(${a.x}px,${a.y}px)` }, { transform: `translate(${(a.x + b.x) / 2}px,${Math.min(a.y, b.y) - 90}px) scale(1.6)` },
      { transform: `translate(${b.x}px,${b.y}px) scale(.4)` }], { duration: 750, easing: 'ease-in-out' }).onfinish = () => d.remove();
  }
}
$('#cartBtn').onclick = () => { $('#drawer').hidden = !$('#drawer').hidden; };
$('#close').onclick = () => { $('#drawer').hidden = true; };
addEventListener('keydown', e => { if (e.key === 'Escape') $('#drawer').hidden = true; });
$('#checkout').onclick = () => { $('#drawer').hidden = true; send('order confirm'); location.hash = 'order'; };

// ---------- chat
function say(text, who, cards = []) {
  const m = el('div', { className: 'msg ' + who, textContent: text });
  if (cards.length) m.append(el('div', { className: 'adds' }, ...cards.map(c =>
    el('button', { textContent: `Add ${c.name}, ${rs(c.price)}`, onclick: e => change(c, 1, e.target) }))));
  $('#log').append(m); $('#log').scrollTop = $('#log').scrollHeight;
}
async function send(text) {
  say(text, 'me');
  try { const r = await api('/chat', { session, text }); say(r.answer, 'bot', r.cards); showCart(r.cart); }
  catch { say(OFFLINE, 'bot'); }
}
$('#form').onsubmit = e => { e.preventDefault(); const t = $('#q').value.trim(); if (t) send(t); $('#q').value = ''; };
const chips = list => $('#chips').replaceChildren(...list.map(t => el('button', { type: 'button', textContent: t, onclick: () => send(t) })));
chips(['menu', 'zinger burger price', 'add 2 zinger', 'what goes with zinger', 'cheezious deal', 'cart', 'trending']);
say('Welcome! What would you like to order today?', 'bot');
showCart({ items: [], total: 0 });

// ---------- menu
api('/menu').then(menu => {
  const show = brand => {
    [...$('#brands').children].forEach(b => b.setAttribute('aria-selected', b.textContent === brand));
    $('#items').replaceChildren(...menu[brand].items.map(i => {
      const card = el('article', { className: 'dish' }, el('h3', { textContent: i.name }), el('span', { textContent: i.category }),
        el('div', {}, el('b', { textContent: rs(i.price) }),
          el('button', { textContent: 'Add to cart', onclick: e => change({ brand, name: i.name }, 1, e.target) })));
      card.onpointermove = e => { const r = card.getBoundingClientRect();
        card.style.transform = `rotateY(${((e.clientX - r.x) / r.width - .5) * 16}deg) rotateX(${(.5 - (e.clientY - r.y) / r.height) * 16}deg)`; };
      card.onpointerleave = () => { card.style.transform = ''; };
      return card;
    }));
  };
  $('#brands').replaceChildren(...Object.keys(menu).map(b => el('button', { textContent: b, role: 'tab', onclick: () => show(b) })));
  show(Object.keys(menu)[0]);
}).catch(() => say(OFFLINE, 'bot'));

// ---------- insights (single-hue bars, direct labels, hover detail)
function bars(title, rows, fmt = v => v) {
  const max = Math.max(...rows.map(r => r.value), 1e-9);
  return el('div', { className: 'chart' }, el('h3', { textContent: title }), ...rows.map(r => {
    const i = el('i'); i.dataset.w = (100 * r.value / max) + '%';
    const row = el('div', { className: 'row' }, el('span', { textContent: r.label }), el('span', { className: 'bar' }, i), el('em', { textContent: fmt(r.value) }));
    row.onpointermove = e => { const t = $('#tip'); t.hidden = false; t.textContent = r.tip || `${r.label}: ${fmt(r.value)}`;
      t.style.left = Math.min(e.clientX + 12, innerWidth - 290) + 'px'; t.style.top = e.clientY + 14 + 'px'; };
    row.onpointerleave = () => { $('#tip').hidden = true; };
    return row;
  }));
}
api('/dashboard').then(R => {
  if (!R.data) { $('#source').textContent = 'No results yet. First run run_all.py.'; return; }
  const stat = (v, label) => el('div', { className: 'stat' }, el('b', { textContent: v.toLocaleString() }), el('span', { textContent: label }));
  $('#stats').replaceChildren(stat(R.data.baskets, 'orders mined'), stat(R.data.users, 'customers'),
    stat(R.rules.rules_after_bonferroni, `rules kept out of ${R.rules.rules_before.toLocaleString()}`), stat(R.clustering.chosen_k, 'customer segments'));
  const ap = R.apriori_vs_pcy;
  $('#charts').replaceChildren(
    bars('Items bought together (lift)', R.rules.top_rules.slice(0, 8).map(r => ({
      label: `${r.antecedent.join(' + ')} and ${r.consequent.join(' + ')}`, value: r.lift,
      tip: `${r.antecedent.join(' + ')} -> ${r.consequent.join(' + ')}: lift ${r.lift}, confidence ${(r.confidence * 100).toFixed(0)}%` })), v => v.toFixed(1)),
    bars('Central items (PageRank)', R.pagerank.top.map(t => ({ label: t.item, value: t.score })), v => v.toFixed(4)),
    bars('Customer segments', R.clustering.segments.map(s => ({ label: `${s.id}: ${s.top_departments.join(', ')}`, value: s.size })), v => v.toLocaleString()),
    bars('New-item suggestions, precision@10', R.recommenders.filter(r => r.exclude_seen).map(r => ({ label: r.model.replaceAll('_', ' '), value: r['precision@10'] })), v => v.toFixed(3)),
    bars('Candidate pairs counted (less is better)', [['A-Priori', 'apriori'], ['PCY', 'pcy'], ['Multistage', 'pcy_multistage'], ['Multihash', 'pcy_multihash']]
      .map(([label, k]) => ({ label, value: ap[k].candidate_pairs })), v => v.toLocaleString()),
    bars('Messy item names matched', [{ label: 'Exact match', value: R.query_matching.exact_match_baseline }, { label: 'Shingles + Jaccard', value: R.query_matching.shingle_with_aliases }], v => Math.round(v * 100) + '%'));
  new IntersectionObserver((es, o) => es.forEach(e => { if (e.isIntersecting) { e.target.querySelectorAll('i').forEach(i => { i.style.width = i.dataset.w; }); o.unobserve(e.target); } }))
    .observe($('#charts'));
  if (R.sample_users.length) chips([...$('#chips').children].map(b => b.textContent).concat('user ' + R.sample_users[0]));
}).catch(() => { $('#source').textContent = OFFLINE; });
