import zipfile
import os

zip_path = r'C:\Users\sange\Desktop\Fraud-Detection-System.zip'
print('Compressing to Desktop...')

with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
    for root, dirs, files in os.walk(r'd:\test'):
        # Exclude massive unused folders
        dirs[:] = [d for d in dirs if d not in ['venv', '__pycache__', '.git', '.idea', '.vscode']]
        for f in files:
            if f == 'zip_code.py':
                continue
            p = os.path.join(root, f)
            # Add files to zip but keep relative structure
            z.write(p, os.path.relpath(p, r'd:\test'))

print(f'Successfully created {zip_path}')
