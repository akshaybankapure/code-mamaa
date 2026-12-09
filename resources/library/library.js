/* Free library pages: reading progress for signed-in readers. Anonymous visitors never call the app. */
(function () {
  if (!/(?:^|;\s*)cm_in=1/.test(document.cookie)) return;
  var api = '/my-library/reads';

  var auth = document.querySelector('[data-auth]');
  if (auth) auth.innerHTML = '<a href="/my-library">My library</a><a class="btn" href="/dashboard">Dashboard</a>';

  function xsrf() {
    var m = document.cookie.match(/(?:^|;\s*)XSRF-TOKEN=([^;]+)/);
    return m ? decodeURIComponent(m[1]) : '';
  }
  function call(method, body) {
    return fetch(api, {
      method: method,
      credentials: 'same-origin',
      headers: { 'Accept': 'application/json', 'Content-Type': 'application/json', 'X-Requested-With': 'XMLHttpRequest', 'X-XSRF-TOKEN': xsrf() },
      body: body ? JSON.stringify(body) : undefined
    }).then(function (r) {
      if (r.status === 401) document.cookie = 'cm_in=; Max-Age=0; path=/';
      if (!r.ok) throw new Error(r.status);
      return r.json();
    });
  }

  call('GET').then(function (d) {
    var read = {};
    (d.reads || []).forEach(function (k) { read[k] = true; });
    document.querySelectorAll('[data-key]').forEach(function (el) {
      if (read[el.getAttribute('data-key')]) el.classList.add('is-read');
    });

    var box = document.querySelector('[data-page]');
    if (!box) return;
    var key = box.getAttribute('data-page');
    var done = function () {
      box.innerHTML = '<span class="read-done">✓ Read. It counts towards your streak.</span><a href="/my-library">Your library progress</a>';
    };
    box.hidden = false;
    if (read[key]) { done(); return; }

    box.innerHTML = '<button type="button" class="btn">Mark as read</button><span class="muted">Or read to the end and it is marked for you.</span>';
    var sent = false, timer = null, start = Date.now();
    var mark = function () {
      if (sent) return;
      sent = true;
      call('POST', { page: key }).then(done, function () { sent = false; });
    };
    box.querySelector('button').addEventListener('click', mark);
    // Reaching the end after a real read (at least 30 seconds on the page) marks it automatically.
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (entries) {
        entries.forEach(function (e) {
          clearTimeout(timer);
          if (e.isIntersecting) timer = setTimeout(mark, Math.max(0, 30000 - (Date.now() - start)));
        });
      }).observe(box);
    }
  }).catch(function () {});
})();
