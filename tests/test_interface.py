"""Test de logique des neuf pages par doublure Streamlit.
Ne constitue pas un test serveur ni navigateur. Exécuter avec ou sans Streamlit.
"""
import sys,types
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'projet_streamlit'))
class Mock(types.ModuleType):
    def __init__(self): super().__init__('streamlit'); self.choix={}; self.charts=0; self.sidebar=self
    def __enter__(self):return self
    def __exit__(self,*args):return False
    def cache_data(self,**kw):return lambda f:f
    cache_resource=cache_data
    def columns(self,x):return [self]*(len(x) if isinstance(x,list) else x)
    def selectbox(self,label,options,**kw):return self.choix.get(kw.get('key'),options[0])
    def radio(self,label,options,**kw):return self.selectbox(label,options,**kw)
    def slider(self,label,*args,**kw):return args[2]
    def form_submit_button(self,*args,**kw):return True
    def plotly_chart(self,fig,**kw):fig.to_json();self.charts+=1
    def __getattr__(self,name):return lambda *a,**kw:self
mock=Mock();sys.modules['streamlit']=mock
import app
from analyse import charger_donnees,lire_resultats
D=charger_donnees();R=lire_resultats()
for name,fn in app.PAGES.items():
    fn(D,R);print('OK',name)
mock.choix={'sim_commune':'06.141.00.01','typ_commune':'06.141.00.01'}
app.page_simulateur(D,R);app.page_typologie(D,R);print('OK cas Casablanca sans historique')
mock.choix={'filtre_region':'Oriental','province_Oriental':'Berkane','type_Oriental_Berkane':'Rurale (R)'}
app.page_exploration(D,R);print('OK filtre Oriental / Berkane / R')
print(f'{mock.charts} figures Plotly construites et sérialisées. Test de logique uniquement.')
