<script>
  import { onMount } from 'svelte';

  const PROVIDERS = [
    { id: 'anthropic', label: 'Anthropic', icon: '🤖', envVar: 'ANTHROPIC_API_KEY' },
    { id: 'openai',    label: 'OpenAI',    icon: '🟢', envVar: 'OPENAI_API_KEY' },
    { id: 'google',    label: 'Google',    icon: '🔵', envVar: 'GOOGLE_API_KEY' },
    { id: 'cohere',    label: 'Cohere',    icon: '🟡', envVar: 'COHERE_API_KEY' },
    { id: 'mistral',   label: 'Mistral',   icon: '🟠', envVar: 'MISTRAL_API_KEY' },
    { id: 'groq',      label: 'Groq',      icon: '⚡', envVar: 'GROQ_API_KEY' },
    { id: 'ollama',    label: 'Ollama',    icon: '🦙', envVar: null },
  ];

  let providerData = {};   // keyed by provider id: { configured, models }
  let apiKeys = {};        // keyed by provider id: string input value
  let saving = {};         // keyed by provider id: bool
  let testing = {};        // keyed by provider id: bool
  let saveMsg = {};        // keyed by provider id: { ok, text }
  let testMsg = {};        // keyed by provider id: { ok, text }
  let loading = true;
  let fetchError = null;

  onMount(async () => {
    try {
      const res = await fetch('/api/providers');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      // Backend returns an array; convert to object keyed by provider id
      const map = {};
      for (const p of data) {
        map[p.provider] = {
          configured: p.connected,
          credential_source: p.credential_source ?? '',
          models: p.models ?? [],
          error: p.error ?? '',
        };
      }
      providerData = map;
    } catch (e) {
      fetchError = e.message;
    } finally {
      loading = false;
    }
  });

  async function saveKey(providerId) {
    saving[providerId] = true;
    saveMsg[providerId] = null;
    try {
      const res = await fetch(`/api/providers/${providerId}/credentials`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ api_key: apiKeys[providerId] ?? '' }),
      });
      const body = await res.json().catch(() => ({}));
      if (res.ok) {
        saveMsg[providerId] = { ok: true, text: 'Saved successfully.' };
        // Refresh configured state
        if (!providerData[providerId]) providerData[providerId] = {};
        providerData[providerId].configured = true;
        providerData = { ...providerData };
        apiKeys[providerId] = '';
      } else {
        saveMsg[providerId] = { ok: false, text: body.detail ?? `Error ${res.status}` };
      }
    } catch (e) {
      saveMsg[providerId] = { ok: false, text: e.message };
    } finally {
      saving[providerId] = false;
      saving = { ...saving };
      saveMsg = { ...saveMsg };
    }
  }

  async function testProvider(providerId) {
    testing[providerId] = true;
    testMsg[providerId] = null;
    try {
      const res = await fetch(`/api/providers/${providerId}/test`, { method: 'POST' });
      const body = await res.json().catch(() => ({}));
      if (res.ok) {
        testMsg[providerId] = { ok: true, text: body.message ?? 'Connection OK.' };
      } else {
        testMsg[providerId] = { ok: false, text: body.detail ?? `Error ${res.status}` };
      }
    } catch (e) {
      testMsg[providerId] = { ok: false, text: e.message };
    } finally {
      testing[providerId] = false;
      testing = { ...testing };
      testMsg = { ...testMsg };
    }
  }
</script>

<svelte:head><title>Models — HaystackBench</title></svelte:head>

<div class="max-w-4xl">
  <div class="mb-8">
    <h1 class="text-3xl font-bold">Model Providers</h1>
    <p class="text-gray-400 mt-1">Configure API credentials and browse available models.</p>
  </div>

  {#if loading}
    <div class="text-gray-400 text-sm">Loading providers…</div>
  {:else if fetchError}
    <div class="text-danger text-sm">Failed to load providers: {fetchError}</div>
  {:else}
    <div class="flex flex-col gap-5">
      {#each PROVIDERS as provider}
        {@const info = providerData[provider.id] ?? {}}
        {@const configured = info.configured ?? false}
        {@const credSource = info.credential_source ?? ''}
        {@const models = info.models ?? []}
        {@const providerError = info.error ?? ''}

        <div class="card">
          <!-- Header row -->
          <div class="flex items-center justify-between mb-4">
            <div class="flex items-center gap-3">
              <span class="text-2xl">{provider.icon}</span>
              <div>
                <h2 class="text-lg font-semibold">{provider.label}</h2>
                {#if provider.envVar}
                  <p class="text-xs text-gray-500 font-mono">{provider.envVar}</p>
                {:else}
                  <p class="text-xs text-gray-500">Local instance — no API key required</p>
                {/if}
              </div>
            </div>
            <div class="flex items-center gap-2">
              {#if configured && credSource === 'env'}
                <span class="badge badge-info text-xs">via env var</span>
              {:else if configured && credSource === 'keyring'}
                <span class="badge badge-info text-xs">via keyring</span>
              {:else if configured && credSource === 'file'}
                <span class="badge badge-info text-xs">via file</span>
              {/if}
              <span class="badge {configured ? 'badge-success' : 'badge-danger'}">
                {configured ? 'Configured' : 'Not configured'}
              </span>
            </div>
          </div>

          <!-- Hint when already configured -->
          {#if configured && credSource === 'env'}
            <p class="text-xs text-gray-400 mb-3">
              Key loaded from <span class="font-mono text-gray-300">{provider.envVar}</span> environment variable.
              To override, enter a new key below.
            </p>
          {:else if configured && credSource === 'file'}
            <p class="text-xs text-gray-400 mb-3">
              Key stored in <span class="font-mono text-gray-300">~/.haystackbench/credentials</span> (mode 600).
              To update, enter a new key below.
            </p>
          {/if}

          <!-- Provider-level error (e.g. SDK not installed) -->
          {#if providerError}
            <p class="text-xs text-warning mb-3">{providerError}</p>
          {/if}

          <!-- API key input (not shown for Ollama which needs no key) -->
          {#if provider.envVar !== null}
            <div class="flex gap-2 mb-3">
              <input
                type="password"
                placeholder={configured ? 'Enter new key to override…' : 'Enter API key…'}
                bind:value={apiKeys[provider.id]}
                class="flex-1 bg-navy-900 border border-gray-700 rounded-lg px-3 py-2 text-sm text-white placeholder-gray-600 focus:outline-none focus:border-accent"
              />
              <button
                class="btn-primary text-sm px-4"
                disabled={saving[provider.id] || !apiKeys[provider.id]}
                on:click={() => saveKey(provider.id)}
              >
                {saving[provider.id] ? 'Saving…' : 'Save'}
              </button>
              <button
                class="btn-ghost text-sm px-4"
                disabled={testing[provider.id]}
                on:click={() => testProvider(provider.id)}
              >
                {testing[provider.id] ? 'Testing…' : 'Test'}
              </button>
            </div>
          {:else}
            <!-- Ollama: test-only -->
            <div class="flex gap-2 mb-3">
              <button
                class="btn-ghost text-sm px-4"
                disabled={testing[provider.id]}
                on:click={() => testProvider(provider.id)}
              >
                {testing[provider.id] ? 'Testing…' : 'Test Connection'}
              </button>
            </div>
          {/if}

          <!-- Status messages -->
          {#if saveMsg[provider.id]}
            <p class="text-xs mb-2 {saveMsg[provider.id].ok ? 'text-success' : 'text-danger'}">
              {saveMsg[provider.id].text}
            </p>
          {/if}
          {#if testMsg[provider.id]}
            <p class="text-xs mb-2 {testMsg[provider.id].ok ? 'text-success' : 'text-danger'}">
              {testMsg[provider.id].text}
            </p>
          {/if}

          <!-- Models list -->
          {#if models.length > 0}
            <div class="mt-3 border-t border-gray-700 pt-3">
              <p class="text-xs text-gray-500 mb-2 uppercase tracking-wide font-semibold">Available Models</p>
              <div class="flex flex-wrap gap-2">
                {#each models as model}
                  <span class="bg-navy-900 text-gray-300 text-xs px-2 py-1 rounded font-mono border border-gray-700"
                    title={model.display_name}>
                    {model.model_id}
                  </span>
                {/each}
              </div>
            </div>
          {/if}
        </div>
      {/each}
    </div>
  {/if}
</div>
