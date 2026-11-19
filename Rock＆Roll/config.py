import os

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.environ.get('WARP_SHARED', os.path.dirname(HERE))

def p(rel):
    rel = rel.replace('\\', '/')
    tail = rel.rstrip('/')
    for base in (os.path.join(HERE, 'code'), os.path.join(HERE, 'data'),
                 os.path.join(HERE, 'outputs'), HERE, SHARED):
        if os.path.exists(os.path.join(base, tail)):
            return os.path.join(base, tail).replace('\\', '/') + (
                '/' if rel.endswith('/') else '')
    return os.path.join(SHARED, tail).replace('\\', '/') + (
        '/' if rel.endswith('/') else '')
