"""Read the supplied FLAME2023 numeric Ch array without importing legacy chumpy."""
import pickle


class _Array:
    pass


class _FlameReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ('chumpy.ch', 'Ch'):
            return _Array
        return super().find_class(module, name)


def load_flame(stream):
    data = _FlameReader(stream, encoding='latin1').load()
    if isinstance(data['shapedirs'], _Array):
        data['shapedirs'] = data['shapedirs'].x
    return data
