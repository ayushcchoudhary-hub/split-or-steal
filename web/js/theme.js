// Runs before first paint. The page opens light unless the reader chose dark before.
(function () {
  try {
    if (window.localStorage.getItem('sos-theme') === 'dark') {
      document.documentElement.classList.add('dark');
    }
  } catch (err) {
    /* storage blocked: stay light */
  }
})();
