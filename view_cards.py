# view_cards.py - Simplified version
from metaflow import Flow
from metaflow.cards import get_cards
import webbrowser
import tempfile

run_id = "1766158537303090"

flow = Flow("Training")
run = flow[run_id]

print(f"Viewing cards for run {run_id}...\n")
print("="*60)

cards_found = []
for step in run:
    print(f"\nStep: {step.id}")
    try:
        # Iterate through tasks (for foreach steps)
        for task in step:
            pathspec = task.pathspec
            try:
                cards = get_cards(task)
                if cards:
                    print(f"  ✓ {pathspec}: Found {len(cards)} card(s)")
                    for i, card in enumerate(cards):
                        try:
                            card_html = card.get() if hasattr(card, 'get') else str(card)
                            if isinstance(card_html, str) and len(card_html) > 100:
                                with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False, encoding='utf-8') as f:
                                    f.write(card_html)
                                    temp_path = f.name
                                
                                card_name = f"card_{i}" if len(cards) > 1 else "card"
                                print(f"    → Opening {card_name}...")
                                webbrowser.open(f"file://{temp_path}")
                                cards_found.append((pathspec, temp_path, card_name))
                        except Exception as e:
                            print(f"    ✗ Error processing card {i}: {e}")
                else:
                    print(f"  ✗ {pathspec}: No cards found")
            except Exception as e:
                print(f"  ✗ {pathspec}: {e}")
    except TypeError:
        # Step is not iterable - try direct access
        try:
            task = step.task
            pathspec = task.pathspec
            cards = get_cards(task)
            if cards:
                print(f"  ✓ {pathspec}: Found {len(cards)} card(s)")
                for i, card in enumerate(cards):
                    try:
                        card_html = card.get() if hasattr(card, 'get') else str(card)
                        if isinstance(card_html, str) and len(card_html) > 100:
                            with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False, encoding='utf-8') as f:
                                f.write(card_html)
                                temp_path = f.name
                            
                            card_name = f"card_{i}" if len(cards) > 1 else "card"
                            print(f"    → Opening {card_name}...")
                            webbrowser.open(f"file://{temp_path}")
                            cards_found.append((pathspec, temp_path, card_name))
                    except Exception as e:
                        print(f"    ✗ Error processing card {i}: {e}")
            else:
                print(f"  ✗ {pathspec}: No cards found")
        except Exception as e:
            print(f"  ✗ {pathspec}: {e}")

print("\n" + "="*60)
print(f"\n✓ Successfully opened {len(cards_found)} cards in your browser!")
if cards_found:
    print("\nCard files saved to:")
    for pathspec, filepath, card_name in cards_found:
        print(f"  {pathspec}")
        print(f"    → {filepath}")