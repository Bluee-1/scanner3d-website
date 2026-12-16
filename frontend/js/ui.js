// Tema terang/gelap + animasi muncul saat scroll (dipakai di semua halaman)
(function () {
  var root = document.documentElement;
  var meta = document.querySelector('meta[name="theme-color"]');

  function apply(theme) {
    root.setAttribute('data-theme', theme);
    if (meta) meta.setAttribute('content', theme === 'dark' ? '#000000' : '#f6f4ef');
  }
  apply(root.getAttribute('data-theme') || 'light');

  var btn = document.getElementById('btn-theme');
  if (btn) {
    btn.addEventListener('click', function () {
      var next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
      apply(next);
      try { localStorage.setItem('theme', next); } catch (e) {}
    });
  }

  // Scrollable lists: fade edges where more content exists
  document.querySelectorAll('.scroll-fade').forEach(function (el) {
    var host = el.parentElement;
    function update() {
      var up = el.scrollTop > 4;
      var down = el.scrollTop + el.clientHeight < el.scrollHeight - 4;
      el.classList.toggle('can-up', up);
      el.classList.toggle('can-down', down);
      if (host) host.classList.toggle('at-end', !down);
    }
    el.addEventListener('scroll', update, { passive: true });
    window.addEventListener('resize', update);
    update();
  });

  var items = document.querySelectorAll('.reveal');
  if (!items.length) return;
  if (!('IntersectionObserver' in window)) {
    items.forEach(function (el) { el.classList.add('in'); });
    return;
  }
  var io = new IntersectionObserver(function (entries) {
    entries.forEach(function (e) {
      if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); }
    });
  }, { threshold: 0.12, rootMargin: '0px 0px -40px 0px' });
  items.forEach(function (el) { io.observe(el); });
})();
