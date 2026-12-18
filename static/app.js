(() => {
  const form = document.getElementById("form");
  const result = document.getElementById("result");
  const submit = document.getElementById("submit");
  const presets = JSON.parse(document.getElementById("presets-data").textContent);
  const chips = Array.from(document.querySelectorAll(".chip"));
  const switches = Array.from(form.querySelectorAll('input[type="checkbox"]'));
  const panes = {
    empty: result.querySelector('[data-pane="empty"]'),
    loading: result.querySelector('[data-pane="loading"]'),
    error: result.querySelector('[data-pane="error"]'),
    done: result.querySelector('[data-pane="done"]'),
  };
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const stacked = window.matchMedia("(max-width: 920px)");

  const kapital = (s) => s.charAt(0).toUpperCase() + s.slice(1);
  const angka = (n) => n.toLocaleString("id-ID", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

  function show(state) {
    result.dataset.state = state;
    if (state !== "done") delete result.dataset.kode;
    Object.entries(panes).forEach(([name, el]) => { el.hidden = name !== state; });
  }

  function readForm() {
    const data = {};
    switches.forEach((el) => { data[el.name] = el.checked ? 1 : 0; });
    data.legs = parseInt(form.querySelector('input[name="legs"]:checked').value, 10);
    return data;
  }

  function fill(values) {
    switches.forEach((el) => { el.checked = values.on.includes(el.name); });
    form.querySelector(`input[name="legs"][value="${values.legs}"]`).checked = true;
  }

  function clearActive() { chips.forEach((c) => c.classList.remove("is-active")); }

  chips.forEach((chip) => {
    chip.addEventListener("click", () => {
      fill(presets[Number(chip.dataset.preset)]);
      clearActive();
      chip.classList.add("is-active");
    });
  });

  // Perubahan manual membatalkan penanda contoh aktif.
  form.addEventListener("change", clearActive);

  document.getElementById("reset").addEventListener("click", () => {
    form.reset();
    clearActive();
    show("empty");
  });

  function render(r) {
    document.getElementById("result-name").textContent = r.kelompok;
    document.getElementById("result-desc").textContent = r.deskripsi;

    const list = document.getElementById("neighbors");
    list.replaceChildren();
    r.tetangga.forEach((t) => {
      const li = document.createElement("li");
      const nama = document.createElement("span");
      nama.className = "n-name";
      nama.textContent = kapital(t.nama);
      const grup = document.createElement("span");
      grup.className = "n-group";
      grup.textContent = t.kelompok;
      const jarak = document.createElement("span");
      jarak.className = "n-dist";
      jarak.textContent = "jarak " + angka(t.jarak);
      li.append(nama, grup, jarak);
      list.append(li);
    });

    document.getElementById("result-vote").textContent =
      `${r.sepakat} dari ${r.k} hewan terdekat berada di kelompok ini.`;

    show("done");
    result.dataset.kode = r.kode;
    result.classList.remove("is-updated");
    void result.offsetWidth; // mulai ulang animasi
    result.classList.add("is-updated");
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    submit.disabled = true;
    show("loading");
    try {
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(readForm()),
      });
      const body = await res.json();
      if (!res.ok) throw new Error(body.error || "Terjadi kesalahan.");
      render(body);
    } catch (err) {
      document.getElementById("error-text").textContent =
        err instanceof TypeError
          ? "Server tidak merespons. Periksa koneksi, lalu coba lagi."
          : err.message;
      show("error");
    } finally {
      submit.disabled = false;
      if (stacked.matches) {
        result.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
      }
    }
  });
})();
