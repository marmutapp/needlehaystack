<script>
  import '../app.css';
  import { page } from '$app/stores';

  const navItems = [
    { href: '/', label: 'Dashboard', icon: '🏠' },
    { href: '/models', label: 'Models', icon: '🤖' },
    { href: '/experiments/new', label: 'New Experiment', icon: '➕' },
    { href: '/results', label: 'Results Library', icon: '📊' },
    { href: '/settings', label: 'Settings', icon: '⚙️' },
  ];
</script>

<div class="flex min-h-screen">
  <!-- Sidebar -->
  <nav class="w-64 bg-navy-800 p-6 flex flex-col gap-1 flex-shrink-0">
    <div class="mb-8">
      <h1 class="text-xl font-bold text-white">HaystackBench</h1>
      <p class="text-xs text-gray-400 mt-1">NIAH Evaluation Framework</p>
    </div>
    {#each navItems as item}
      <a
        href={item.href}
        class="flex items-center gap-3 px-3 py-2 rounded-lg text-sm transition-colors
               {$page.url.pathname === item.href
                 ? 'bg-accent text-white font-medium'
                 : 'text-gray-300 hover:bg-navy-700 hover:text-white'}"
      >
        <span>{item.icon}</span>
        <span>{item.label}</span>
      </a>
    {/each}

    <div class="mt-auto pt-4 border-t border-gray-700">
      <p class="text-xs text-gray-500">v0.1.0</p>
    </div>
  </nav>

  <!-- Main content -->
  <main class="flex-1 overflow-auto p-8">
    <slot />
  </main>
</div>
