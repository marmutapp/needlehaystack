"""Paul Graham essay haystack source.

The Paul Graham corpus is the standard NIAH evaluation haystack,
first used by Gregory Kamradt in his original NIAH implementation.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

_CACHE_PATH = Path(os.path.expanduser("~/.haystackbench/pg_essays.txt"))

# A representative multi-essay excerpt used as the built-in fallback.
# This avoids any network dependency for basic usage.
_BUILTIN_EXCERPT = """What You'll Wish You'd Known

When I said I was speaking at a high school, my friends were curious. What will you say to high
schoolers? So I asked them, what do you wish someone had told you in high school? Their answers
were remarkably similar. So I'm going to tell you what we all wish someone had told us.

I'll start by telling you something you don't have to know in high school: what you want to do
with your life. People are always asking you this, so you think you're supposed to know the
answer. But adults ask this mainly as a conversation starter. They want to know what sort of
person you are, and this question is just a way of starting. It's not like they expect you to
have a definite answer.

The most important thing is to not fake it. If you're not interested in something, don't try to
seem like you are. People can tell, and you'll waste a lot of time. Work on things that genuinely
interest you, not things that sound impressive. The former leads to the latter anyway.

Keep Your Identity Small

I finally realized today why politics and religion yield such uniquely fruitless arguments.
Normal everyday disagreements are usually resolved by collecting evidence, and sometimes by
argument. You have a disagreement about what year something happened, and you look it up. You
have a disagreement about whether evolution is true, and you look at the evidence. Eventually
one side changes their mind.

But in politics and religion, the most intractable arguments are about identity. You can't win
an argument about abortion by showing someone evidence. They don't care about the evidence,
because the conclusion is predetermined by their identity. The way to handle this is to keep
your identity small. The more labels you use to describe yourself, the more you'll feel that
you need to defend those labels.

How to Do What You Love

To do something well you have to like it. That idea is not exactly novel. We've got it down to
four words: "Do what you love." But it's not enough just to tell people that. Doing what you
love is complicated.

The very idea is foreign to what most of us learn as kids. When I was a kid, it seemed as if
work and fun were opposites by definition. Life had two states: some of the time adults were
making you do things, and that was called work; the rest of the time you could do what you
wanted, and that was called playing.

It's hard to find work you love; I won't pretend otherwise. But it's not as hard as most people
think, because most people don't try hard enough. By that I don't mean they don't work hard
enough. I mean they don't try enough different things. They assume their job should be doing
something they've always done, and they don't look for other possibilities.

Hackers and Painters

When I finished grad school in computer science I went to art school to study painting. A lot of
people seemed surprised by this. I didn't seem to them like a painter. They seemed to think of
computer science and fine art as extremely different kinds of work.

Actually, there are a lot of similarities. Like hacking, painting is a craft. You learn it by
doing it. Skilled hackers are often described as "creative," and skilled painters are often
described as being good at problem solving. What makes hacking and painting different from other
fields is that in both, the goal is to create something new, not just implement existing ideas.

The reason hackers and painters are so similar is that both are making things. Builders of any
kind often have a lot in common. And the best work — in any field — is always a combination of
technical skill and artistic judgment.

Schlep Blindness

There's a kind of work I call "schlep blindness." It's when you can't even see a problem because
it involves something tedious or scary. Stripe is one of many examples of a startup that was
started because the founders didn't have schlep blindness. Generating automated invoices and
accepting credit cards online were notoriously painful for developers. But this pain was so well
known that everyone assumed it would be too hard to fix. The conventional wisdom was to avoid it.

The Stripe founders didn't have this blindness. They saw the problem clearly and decided to fix
it. Their startup is now worth billions of dollars. If you want to start a startup, you should
look for problems that other people have been ignoring because they seem too hard. These are the
best opportunities, precisely because everyone else has been avoiding them.

Cities and Ambition

Great cities attract ambitious people. You can sense it when you walk around one. In a hundred
subtle ways, the city sends you a message: you could do more; you should try harder; your life
could be better. Boston says this by being a university town. New York says it by being expensive.
Silicon Valley says it by being where the successful live.

What is your city's message? Is it about money? Fame? Power? Art? Helping people? This isn't
trivial, because different messages attract different people. The city you choose shapes who you
become. You gradually take on the values of the community you're in.

Taste

To do good work you need, among other things, good taste. This is not a mysterious or subjective
quality. It's something you can learn, by doing the work and noticing what's good. The best way
to develop taste is to study examples of great work. In programming, that means reading the code
of the best programmers. In writing, that means reading the best writers. You have to look at a
lot of examples to develop a sense of what distinguishes the good from the merely adequate.

Taste is the ability to tell what's good from what's bad. In any creative field, this is the most
important skill. Everything else can be learned through practice, but taste can only be developed
through exposure to good work and careful attention to why it's good.

What Startups Are Really Like

I'm in a good position to know what startups are like, because I've both started them and funded
them. A startup is a company designed to grow fast. Being newly founded does not in itself make
a company a startup. Nor is it necessary for a startup to work on technology, or take venture
funding, or have some sort of exit. The only essential thing is growth.

Most businesses are not designed to grow fast. Most businesses are designed to last forever, doing
the same thing they already do. A startup is a bet on fast growth. You pick a problem and try to
find the fastest path to solving it. This means startups are inherently risky: if you don't grow,
you fail. But if you do grow, the rewards are extraordinary.
"""


def get_paul_graham_text(min_chars: int = 50000) -> str:
    """Get Paul Graham essay text for use as a haystack.

    Checks the local cache first, then returns the built-in excerpt.
    Repeats the excerpt to meet the minimum character requirement.

    Args:
        min_chars: Minimum character length needed.

    Returns:
        Text string suitable for use as a haystack.
    """
    # Try local cache first
    if _CACHE_PATH.exists():
        try:
            text = _CACHE_PATH.read_text(encoding="utf-8")
            if len(text) >= min_chars:
                return text
        except OSError:
            pass

    # Use and repeat built-in excerpt
    base = _BUILTIN_EXCERPT.strip()
    result = base
    separator = "\n\n---\n\n"
    while len(result) < min_chars:
        result = result + separator + base
    return result
