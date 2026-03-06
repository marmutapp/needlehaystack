<script>
  import { onMount } from 'svelte';

  const PROVIDERS = [
    'anthropic', 'openai', 'google', 'mistral', 'cohere', 'groq', 'ollama',
  ];

  // ── Custom Models state ────────────────────────────────────────────────────
  let customModels = [];
  let loading = true;
  let loadError = null;

  let form = emptyModelForm();
  let saving = false;
  let saveError = null;
  let saveSuccess = false;

  let deletingKey = null;
  let deleteError = null;

  function emptyModelForm() {
    return {
      provider: 'anthropic',
      model_id: '',
      display_name: '',
      max_context_tokens: '',
      cost_per_1m_prompt: '',
      cost_per_1m_completion: '',
    };
  }

  // ── Custom Needles state ───────────────────────────────────────────────────
  let customNeedles = [];
  let needlesLoading = true;
  let needlesLoadError = null;

  let needleForm = emptyNeedleForm();
  let editingNeedleId = null;   // null = adding new; number = editing existing
  let needleSaving = false;
  let needleSaveError = null;
  let needleSaveSuccess = false;
  let deletingNeedleId = null;
  let needleDeleteError = null;

  function emptyNeedleForm() {
    return { name: '', needle_text: '', expected_answer: '', question: '' };
  }

  // ── Lifecycle ─────────────────────────────────────────────────────────────
  onMount(() => { fetchModels(); fetchNeedles(); });

  async function fetchModels() {
    loading = true;
    loadError = null;
    try {
      const res = await fetch('/api/settings/models');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      customModels = await res.json();
    } catch (e) {
      loadError = e.message;
    } finally {
      loading = false;
    }
  }

  async function fetchNeedles() {
    needlesLoading = true;
    needlesLoadError = null;
    try {
      const res = await fetch('/api/settings/needles');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      customNeedles = await res.json();
    } catch (e) {
      needlesLoadError = e.message;
    } finally {
      needlesLoading = false;
    }
  }

  // ── Helpers ───────────────────────────────────────────────────────────────
  function formatCtx(n) {
    if (n >= 1_000_000) return (n / 1_000_000).toFixed(1) + 'M';
    if (n >= 1_000)     return Math.round(n / 1_000) + 'K';
    return String(n);
  }

  function groupByProvider(models) {
    const groups = {};
    for (const m of models) {
      (groups[m.provider] ??= []).push(m);
    }
    return groups;
  }

  $: grouped = groupByProvider(customModels);

  // ── Model actions ─────────────────────────────────────────────────────────
  async function saveModel() {
    saveError = null;
    saveSuccess = false;

    const ctx = parseInt(form.max_context_tokens, 10);
    if (!form.model_id.trim())     { saveError = 'Model ID is required.';                return; }
    if (!form.display_name.trim()) { saveError = 'Display name is required.';            return; }
    if (isNaN(ctx) || ctx < 256)   { saveError = 'Context window must be ≥ 256 tokens.'; return; }

    saving = true;
    try {
      const res = await fetch('/api/settings/models', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          provider:              form.provider,
          model_id:              form.model_id.trim(),
          display_name:          form.display_name.trim(),
          max_context_tokens:    ctx,
          cost_per_1m_prompt:    parseFloat(form.cost_per_1m_prompt)    || 0,
          cost_per_1m_completion:parseFloat(form.cost_per_1m_completion) || 0,
        }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail ?? `HTTP ${res.status}`);
      }
      saveSuccess = true;
      form = emptyModelForm();
      await fetchModels();
    } catch (e) {
      saveError = e.message;
    } finally {
      saving = false;
    }
  }

  async function deleteModel(provider, modelId) {
    const key = `${provider}/${modelId}`;
    deletingKey = key;
    deleteError = null;
    try {
      const res = await fetch(`/api/settings/models/${provider}/${modelId}`, { method: 'DELETE' });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail ?? `HTTP ${res.status}`);
      }
      await fetchModels();
    } catch (e) {
      deleteError = e.message;
    } finally {
      deletingKey = null;
    }
  }

  function editModel(m) {
    form = {
      provider:              m.provider,
      model_id:              m.model_id,
      display_name:          m.display_name,
      max_context_tokens:    String(m.max_context_tokens),
      cost_per_1m_prompt:    String(m.cost_per_1m_prompt),
      cost_per_1m_completion:String(m.cost_per_1m_completion),
    };
    saveSuccess = false;
    saveError   = null;
    document.getElementById('custom-model-form')?.scrollIntoView({ behavior: 'smooth' });
  }

  // ── Needle actions ────────────────────────────────────────────────────────
  async function saveNeedle() {
    needleSaveError = null;
    needleSaveSuccess = false;
    if (!needleForm.needle_text.trim())    { needleSaveError = 'Needle text is required.';     return; }
    if (!needleForm.expected_answer.trim()){ needleSaveError = 'Expected answer is required.'; return; }

    needleSaving = true;
    try {
      const url = editingNeedleId != null
        ? `/api/settings/needles/${editingNeedleId}`
        : '/api/settings/needles';
      const method = editingNeedleId != null ? 'PUT' : 'POST';
      const res = await fetch(url, {
        method,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name:            needleForm.name.trim(),
          needle_text:     needleForm.needle_text.trim(),
          expected_answer: needleForm.expected_answer.trim(),
          question:        needleForm.question.trim(),
        }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail ?? `HTTP ${res.status}`);
      }
      needleSaveSuccess = true;
      needleForm = emptyNeedleForm();
      editingNeedleId = null;
      await fetchNeedles();
    } catch (e) {
      needleSaveError = e.message;
    } finally {
      needleSaving = false;
    }
  }

  async function deleteNeedle(id) {
    deletingNeedleId = id;
    needleDeleteError = null;
    try {
      const res = await fetch(`/api/settings/needles/${id}`, { method: 'DELETE' });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail ?? `HTTP ${res.status}`);
      }
      await fetchNeedles();
    } catch (e) {
      needleDeleteError = e.message;
    } finally {
      deletingNeedleId = null;
    }
  }

  function editNeedle(n) {
    editingNeedleId = n.id;
    needleForm = {
      name:            n.name || '',
      needle_text:     n.needle_text,
      expected_answer: n.expected_answer,
      question:        n.question || '',
    };
    needleSaveSuccess = false;
    needleSaveError   = null;
    document.getElementById('custom-needle-form')?.scrollIntoView({ behavior: 'smooth' });
  }

  function cancelNeedleEdit() {
    editingNeedleId = null;
    needleForm = emptyNeedleForm();
    needleSaveError = null;
    needleSaveSuccess = false;
  }
</script>

<svelte:head><title>Settings — HaystackBench</title></svelte:head>

<div class="max-w-3xl">
  <div class="mb-8">
    <h1 class="text-3xl font-bold">Settings</h1>
    <p class="text-gray-400 mt-1">Manage custom models, custom needles, and application preferences.</p>
  </div>

  <!-- ── Section: Custom Models ── -->
  <section class="mb-10">
    <h2 class="text-lg font-semibold mb-1">Custom Models</h2>
    <p class="text-sm text-gray-400 mb-5">
      Add models that aren't in the built-in list, or override pricing for existing ones.
      Custom models appear alongside built-in models in the experiment wizard.
    </p>

    <!-- Add / Edit form -->
    <div class="card mb-6" id="custom-model-form">
      <h3 class="text-sm font-semibold mb-4 text-gray-300">Add / Update Model</h3>

      <!-- Row 1: Provider + Model ID -->
      <div class="grid grid-cols-2 gap-4 mb-4">
        <div>
          <label for="cm-provider" class="block text-xs text-gray-400 mb-1 uppercase tracking-wide font-semibold">Provider</label>
          <select
            id="cm-provider"
            bind:value={form.provider}
            class="w-full bg-navy-900 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-accent"
          >
            {#each PROVIDERS as p}
              <option value={p}>{p}</option>
            {/each}
          </select>
        </div>
        <div>
          <label for="cm-model-id" class="block text-xs text-gray-400 mb-1 uppercase tracking-wide font-semibold">Model ID</label>
          <input
            id="cm-model-id"
            type="text"
            placeholder="e.g. gpt-5-ultra"
            bind:value={form.model_id}
            class="w-full bg-navy-900 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white placeholder-gray-600 focus:outline-none focus:border-accent font-mono"
          />
          <p class="text-xs text-gray-500 mt-1">The exact string sent in API calls.</p>
        </div>
      </div>

      <!-- Row 2: Display name + Context window -->
      <div class="grid grid-cols-2 gap-4 mb-4">
        <div>
          <label for="cm-display-name" class="block text-xs text-gray-400 mb-1 uppercase tracking-wide font-semibold">Display Name</label>
          <input
            id="cm-display-name"
            type="text"
            placeholder="e.g. GPT-5 Ultra"
            bind:value={form.display_name}
            class="w-full bg-navy-900 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white placeholder-gray-600 focus:outline-none focus:border-accent"
          />
        </div>
        <div>
          <label for="cm-ctx-tokens" class="block text-xs text-gray-400 mb-1 uppercase tracking-wide font-semibold">Context Window (tokens)</label>
          <input
            id="cm-ctx-tokens"
            type="number"
            placeholder="e.g. 1048576"
            min="256"
            bind:value={form.max_context_tokens}
            class="w-full bg-navy-900 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white placeholder-gray-600 focus:outline-none focus:border-accent font-mono"
          />
        </div>
      </div>

      <!-- Row 3: Pricing -->
      <div class="grid grid-cols-2 gap-4 mb-5">
        <div>
          <label for="cm-cost-prompt" class="block text-xs text-gray-400 mb-1 uppercase tracking-wide font-semibold">
            Input price (USD / 1M tokens)
          </label>
          <input
            id="cm-cost-prompt"
            type="number"
            placeholder="e.g. 2.50"
            min="0"
            step="0.01"
            bind:value={form.cost_per_1m_prompt}
            class="w-full bg-navy-900 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white placeholder-gray-600 focus:outline-none focus:border-accent font-mono"
          />
        </div>
        <div>
          <label for="cm-cost-completion" class="block text-xs text-gray-400 mb-1 uppercase tracking-wide font-semibold">
            Output price (USD / 1M tokens)
          </label>
          <input
            id="cm-cost-completion"
            type="number"
            placeholder="e.g. 10.00"
            min="0"
            step="0.01"
            bind:value={form.cost_per_1m_completion}
            class="w-full bg-navy-900 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white placeholder-gray-600 focus:outline-none focus:border-accent font-mono"
          />
        </div>
      </div>

      {#if saveError}
        <p class="text-danger text-sm mb-3">Error: {saveError}</p>
      {/if}
      {#if saveSuccess}
        <p class="text-green-400 text-sm mb-3">Model saved successfully.</p>
      {/if}

      <button
        class="btn-primary px-5 py-2 text-sm"
        disabled={saving}
        on:click={saveModel}
      >
        {saving ? 'Saving…' : 'Save Model'}
      </button>
    </div>

    <!-- Existing custom models -->
    {#if loading}
      <p class="text-gray-400 text-sm">Loading…</p>
    {:else if loadError}
      <p class="text-danger text-sm">Failed to load custom models: {loadError}</p>
    {:else if customModels.length === 0}
      <div class="rounded-lg border border-gray-700 bg-navy-900 px-5 py-8 text-center">
        <p class="text-gray-500 text-sm">No custom models yet.</p>
        <p class="text-gray-600 text-xs mt-1">Use the form above to add one.</p>
      </div>
    {:else}
      {#if deleteError}
        <p class="text-danger text-sm mb-3">Delete failed: {deleteError}</p>
      {/if}
      {#each Object.entries(grouped) as [provider, models]}
        <div class="mb-4">
          <p class="text-xs text-gray-500 uppercase tracking-wide font-semibold mb-2">{provider}</p>
          <div class="rounded-lg border border-gray-700 overflow-hidden">
            <table class="w-full text-sm">
              <thead>
                <tr class="border-b border-gray-700 bg-navy-900">
                  <th class="text-left px-4 py-2 text-xs text-gray-400 font-semibold">Model ID</th>
                  <th class="text-left px-4 py-2 text-xs text-gray-400 font-semibold">Display Name</th>
                  <th class="text-right px-4 py-2 text-xs text-gray-400 font-semibold">Context</th>
                  <th class="text-right px-4 py-2 text-xs text-gray-400 font-semibold">Input $/1M</th>
                  <th class="text-right px-4 py-2 text-xs text-gray-400 font-semibold">Output $/1M</th>
                  <th class="px-4 py-2"></th>
                </tr>
              </thead>
              <tbody>
                {#each models as m}
                  <tr class="border-b border-gray-800 last:border-0 hover:bg-navy-900/50">
                    <td class="px-4 py-2 font-mono text-xs text-white">{m.model_id}</td>
                    <td class="px-4 py-2 text-gray-300">{m.display_name}</td>
                    <td class="px-4 py-2 text-right font-mono text-gray-300">{formatCtx(m.max_context_tokens)}</td>
                    <td class="px-4 py-2 text-right font-mono text-gray-300">${m.cost_per_1m_prompt.toFixed(2)}</td>
                    <td class="px-4 py-2 text-right font-mono text-gray-300">${m.cost_per_1m_completion.toFixed(2)}</td>
                    <td class="px-4 py-2 text-right whitespace-nowrap">
                      <button
                        class="text-xs text-accent hover:text-white mr-3 transition-colors"
                        on:click={() => editModel(m)}
                      >
                        Edit
                      </button>
                      <button
                        class="text-xs text-danger hover:text-white transition-colors"
                        disabled={deletingKey === `${m.provider}/${m.model_id}`}
                        on:click={() => deleteModel(m.provider, m.model_id)}
                      >
                        {deletingKey === `${m.provider}/${m.model_id}` ? '…' : 'Delete'}
                      </button>
                    </td>
                  </tr>
                {/each}
              </tbody>
            </table>
          </div>
        </div>
      {/each}
    {/if}
  </section>

  <!-- ── Section: Custom Needles ── -->
  <section class="mb-10">
    <h2 class="text-lg font-semibold mb-1">Custom Needle Library</h2>
    <p class="text-sm text-gray-400 mb-5">
      Define your own needles with exact text and expected answers.
      In the experiment wizard you can select from this library instead of
      using synthetic needle generation.
    </p>

    <!-- Add / Edit form -->
    <div class="card mb-6" id="custom-needle-form">
      <div class="flex items-center justify-between mb-4">
        <h3 class="text-sm font-semibold text-gray-300">
          {editingNeedleId != null ? 'Edit Needle' : 'Add Needle'}
        </h3>
        {#if editingNeedleId != null}
          <button class="text-xs text-gray-500 hover:text-gray-300" on:click={cancelNeedleEdit}>
            Cancel edit
          </button>
        {/if}
      </div>

      <!-- Name (optional label) -->
      <div class="mb-4">
        <label for="nl-name" class="block text-xs text-gray-400 mb-1 uppercase tracking-wide font-semibold">
          Label <span class="normal-case font-normal text-gray-600">(optional)</span>
        </label>
        <input
          id="nl-name"
          type="text"
          placeholder="e.g. Magic number in intro paragraph"
          bind:value={needleForm.name}
          class="w-full bg-navy-900 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white placeholder-gray-600 focus:outline-none focus:border-accent"
        />
      </div>

      <!-- Needle text -->
      <div class="mb-4">
        <label for="nl-text" class="block text-xs text-gray-400 mb-1 uppercase tracking-wide font-semibold">
          Needle Text <span class="text-danger">*</span>
        </label>
        <textarea
          id="nl-text"
          rows="3"
          placeholder="The sentence or passage injected into the haystack. e.g. The password for the main vault is 7829-ZETA."
          bind:value={needleForm.needle_text}
          class="w-full bg-navy-900 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white placeholder-gray-600 focus:outline-none focus:border-accent resize-y"
        ></textarea>
        <p class="text-xs text-gray-500 mt-1">This text is inserted verbatim into the haystack document.</p>
      </div>

      <!-- Expected answer -->
      <div class="mb-4">
        <label for="nl-expected" class="block text-xs text-gray-400 mb-1 uppercase tracking-wide font-semibold">
          Expected Answer <span class="text-danger">*</span>
        </label>
        <input
          id="nl-expected"
          type="text"
          placeholder="e.g. 7829-ZETA"
          bind:value={needleForm.expected_answer}
          class="w-full bg-navy-900 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white placeholder-gray-600 focus:outline-none focus:border-accent font-mono"
        />
        <p class="text-xs text-gray-500 mt-1">The exact value the model should return. Used for scoring.</p>
      </div>

      <!-- Custom question (optional) -->
      <div class="mb-5">
        <label for="nl-question" class="block text-xs text-gray-400 mb-1 uppercase tracking-wide font-semibold">
          Custom Question <span class="normal-case font-normal text-gray-600">(optional)</span>
        </label>
        <input
          id="nl-question"
          type="text"
          placeholder="e.g. What is the password for the main vault?"
          bind:value={needleForm.question}
          class="w-full bg-navy-900 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white placeholder-gray-600 focus:outline-none focus:border-accent"
        />
        <p class="text-xs text-gray-500 mt-1">
          The question sent to the model. If left empty, a question is automatically
          generated from the needle text.
        </p>
      </div>

      {#if needleSaveError}
        <p class="text-danger text-sm mb-3">Error: {needleSaveError}</p>
      {/if}
      {#if needleSaveSuccess}
        <p class="text-green-400 text-sm mb-3">Needle saved successfully.</p>
      {/if}

      <button
        class="btn-primary px-5 py-2 text-sm"
        disabled={needleSaving}
        on:click={saveNeedle}
      >
        {needleSaving ? 'Saving…' : editingNeedleId != null ? 'Update Needle' : 'Add Needle'}
      </button>
    </div>

    <!-- Existing needles list -->
    {#if needlesLoading}
      <p class="text-gray-400 text-sm">Loading…</p>
    {:else if needlesLoadError}
      <p class="text-danger text-sm">Failed to load needles: {needlesLoadError}</p>
    {:else if customNeedles.length === 0}
      <div class="rounded-lg border border-gray-700 bg-navy-900 px-5 py-8 text-center">
        <p class="text-gray-500 text-sm">No custom needles yet.</p>
        <p class="text-gray-600 text-xs mt-1">Use the form above to add one.</p>
      </div>
    {:else}
      {#if needleDeleteError}
        <p class="text-danger text-sm mb-3">Delete failed: {needleDeleteError}</p>
      {/if}
      <div class="rounded-lg border border-gray-700 overflow-hidden">
        <table class="w-full text-sm">
          <thead>
            <tr class="border-b border-gray-700 bg-navy-900">
              <th class="text-left px-4 py-2 text-xs text-gray-400 font-semibold">Label</th>
              <th class="text-left px-4 py-2 text-xs text-gray-400 font-semibold">Needle Text</th>
              <th class="text-left px-4 py-2 text-xs text-gray-400 font-semibold">Expected Answer</th>
              <th class="text-left px-4 py-2 text-xs text-gray-400 font-semibold">Question</th>
              <th class="px-4 py-2"></th>
            </tr>
          </thead>
          <tbody>
            {#each customNeedles as n}
              <tr class="border-b border-gray-800 last:border-0 hover:bg-navy-900/50 align-top">
                <td class="px-4 py-2 text-gray-400 text-xs whitespace-nowrap">
                  {#if n.name}{n.name}{:else}<span class="italic text-gray-600">—</span>{/if}
                </td>
                <td class="px-4 py-2 text-gray-300 text-xs max-w-xs">
                  <span class="line-clamp-2" title={n.needle_text}>{n.needle_text}</span>
                </td>
                <td class="px-4 py-2 font-mono text-xs text-white whitespace-nowrap">{n.expected_answer}</td>
                <td class="px-4 py-2 text-gray-400 text-xs max-w-xs">
                  {#if n.question}
                    <span class="line-clamp-1" title={n.question}>{n.question}</span>
                  {:else}
                    <span class="italic text-gray-600">auto</span>
                  {/if}
                </td>
                <td class="px-4 py-2 text-right whitespace-nowrap">
                  <button
                    class="text-xs text-accent hover:text-white mr-3 transition-colors"
                    on:click={() => editNeedle(n)}
                  >Edit</button>
                  <button
                    class="text-xs text-danger hover:text-white transition-colors"
                    disabled={deletingNeedleId === n.id}
                    on:click={() => deleteNeedle(n.id)}
                  >
                    {deletingNeedleId === n.id ? '…' : 'Delete'}
                  </button>
                </td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
    {/if}
  </section>
</div>

<style>
  .line-clamp-2 {
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
  }
  .line-clamp-1 {
    display: -webkit-box;
    -webkit-line-clamp: 1;
    -webkit-box-orient: vertical;
    overflow: hidden;
  }
</style>
