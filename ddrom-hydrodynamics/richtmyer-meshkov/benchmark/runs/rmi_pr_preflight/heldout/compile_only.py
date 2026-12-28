from campaign import build,driver,progress
from plan import proposal
import ast,inspect,os
p=proposal()
for s in p['methods']:
    d=driver(s['driver'])
    keys={node.attr for node in ast.walk(ast.parse(inspect.getsource(d.calculate))) if isinstance(node,ast.Attribute) and isinstance(node.value,ast.Name) and node.value.id=='args' and isinstance(node.ctx,ast.Load)}
    diff=keys-set(s['settings'])-{'check','tag','family'}
    assert not diff,(s['id'],diff)
    if s['family']=='pod':
        progress(s['id'],s['source'])
        build(s['driver'],s['source'])
print('Ready',build.cache_info())
