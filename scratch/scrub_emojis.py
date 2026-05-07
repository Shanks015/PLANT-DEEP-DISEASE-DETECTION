import os
import re

def scrub_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    replacements = {
        '⚠': '[WARN]',
        '📊': '[DATA]',
        '★': '*',
        '🖥': '[DEVICE]',
        '→': '->',
        '–': '-',
        '──': '--',
        '✅': '[OK]',
        '⚙️': '[CONFIG]',
        '🚀': '[LAUNCH]',
        '📝': '[INFO]',
        '🔍': '[SEARCH]',
        '🧪': '[TEST]',
    }
    
    new_content = content
    for char, repl in replacements.items():
        new_content = new_content.replace(char, repl)
    
    if new_content != content:
        print(f"Scrubbed {file_path}")
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(new_content)

def scrub_dir(directory):
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith('.py') or file.endswith('.yaml'):
                scrub_file(os.path.join(root, file))

if __name__ == "__main__":
    scrub_dir('src')
    scrub_dir('scripts')
    scrub_dir('configs')
