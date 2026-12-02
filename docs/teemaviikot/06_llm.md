# 6: Suuret kielimallit

!!! info

    Jos luet tätä vuonna 2026, huomaa, että **sinä olet jo todennäköisesti suorittanut tämän viikon sisällön**. Tämä sisältö oli alunperin osa Syväoppimien I -kurssia, mutta sisältö migratoitiin tänne, koska kurssin työmäärä ei enää vastannut 5 op kokonaisuutta.

    Opettaja on ollut yhteydessä kaikkiin heihin, joilta puuttuu kyseisen kurssitoteutuksen suoritus. He joutuvat tekemään tämän myös vuonna 2026. Jos nyt on vuosi 2026, ja opettaja ei ole ollut sinuun yhteydessä, tämä ei koskettane sinua.

    Tämä infolaatikko poistetaan vuonna 2027 turhana.

Aloitetaan töksäyttämällä heti alkuun määritelmä siitä, mikä transformer on: se on [Attention is All You Need](https://arxiv.org/abs/1706.03762)-artikkelissa vuonna 2017 esitelty neuroverkkopohjainen arkkitehtuuri, joka on suunniteltu erityisesti käsittelemään kieltä, mutta arkkitehtuuri on sittemmin taipunut myös muun datan käsittelyyn (kuten edellisellä viikolla ViT-mallin yhteydessä nähtiin). Artikkelin tiivistelmä kertoo paljon:

> "We propose a new simple network architecture, the Transformer,
> based solely on attention mechanisms, dispensing with recurrence and convolutions
> entirely. Experiments on two machine translation tasks show these models to
> be superior in quality while being more parallelizable and requiring significantly
> less time to train."
>
> – Ashish Vaswani et. al. [^attention2017]

!!! danger

    Termeissä sekaannusvaara. Yleisesti käytetty Hugging Facen Python-kirjasto on nimeltään `transformers`, mutta se ei ole sama asia kuin transformer-arkkitehtuuri. Hugging Facen `transformers`-kirjasto on nimetty sen mukaan, että se tarjoaa työkaluja transformer-pohjaisten mallien rakentamiseen ja hyödyntämiseen.

## Motivaatio: RNN:n haasteet

> "The big limitation of encoder–decoder RNNs is that the RNN can’t directly access earlier hidden states from the encoder during the decoding phase. Consequently, it relies solely on the current hidden state, which encapsulates all relevant information. This can lead to a loss of context, especially in complex sentences where dependencies might span long distances."
>
> — Sebastian Raschka [^llmfromscratch]

Syväoppiminen I -kurssilla opit, että LSTM- ja GRU-mallit paikkasivat perus-RNN:n ongelmia, mutta eivät täysin ratkaisseet niitä — kaikki tässä luvussa RNN:stä sanottu koskeekin koko rekurrenttien verkkojen perhettä (RNN, LSTM ja GRU). Erityisesti pitkät riippuvuudet ja kontekstin vaikutus sanan merkitykseen aiheuttivat haasteita. Palaako se kuusi vai palaako kuusi? Jääneitä ongelmia olivat siis ainakin [^buildingaiagents]:

- **Kohdistus (engl. _alignment_):** Käännöksessä eri kielten sanajärjestys ja rakenteet vaativat kohdennusta. Esimerkiksi `the cat` kummatkin sanat viittaavat suomenkielisessä käännöksessä many-to-one -hengessä sanaan `kissa`.
- **Katoavat tai räjähtävät gradientit:** Vaikka LSTM toi ratkaisuja, ongelma ei poistunut.
- **Ei-parallelisoitavuus:** RNN:n aikaisemmat tilat vaikuttavat nykyiseen tilaan, mikä estää tehokkaan rinnakkaisprosessoinnin.

Attention ei itsessään ole uusi keksintö: se kehitettiin alun perin juuri RNN-pohjaisten seq2seq-mallien parannukseksi (voit kurkata historiaa [Attention (machine learning)](<https://en.wikipedia.org/wiki/Attention_(machine_learning)>)-Wikipedia-artikkelista). RNN + Attention ratkaisi kohdistus- ja kontekstipullonkaulan, mutta vasta vuonna 2017 esitelty **Transformer-arkkitehtuuri** korvasi _recurrencen_ eli RNN:stä tutun syklisyyden kokonaan attention-mekanismilla. [^dlwithpython] Alla oleva taulukko hahmottaa tämän kehityspolun ennen kuin pureudumme tarkemmin attentioniin.

!!! info "Piilotilojen merkinnät"

    [Syväoppiminen I -kurssin RNN-materiaalissa](https://sourander.github.io/syvaoppiminen/kieli/rnn/) RNN:n piilotilaa (_hidden state_) merkittiin $h^{(t)}$ (ja koodissa `h_t`), jossa $t$ oli aika-askel. Encoder–Decoder- ja attention-malleissa enkooderin ja dekooderin piilotilat erotellaan toisistaan alaindekseillä:

    - **$h_s$** (_source_): enkooderin piilotila lähdesekvenssin aika-askeleella $s$.
    - **$h_t$** (_target_): dekooderin nykyinen piilotila tulostesekvenssin aika-askeleella $t$.

    Attention-mekanismi vertaa dekooderin tilaa $h_t$ kaikkiin enkooderin tiloihin $h_s$ ja muodostaa niistä dynaamisen kontekstivektorin jokaiselle dekooderin askeleelle.

| Arkkitehtuuri           | Rakenne                                     | Kontekstin välitys                     | Rinnakkainen koulutus | Ratkaistut ongelmat                        |
| ----------------------- | ------------------------------------------- | -------------------------------------- | --------------------- | ------------------------------------------ |
| **Perinteinen seq2seq** | RNN-enkooderi + dekooderi                   | Kiinteä kontekstivektori               | Ei                    | Eri pituiset syöte ja tuloste              |
| **Seq2seq + Attention** | RNN-enkooderi + dekooderi + cross-attention | Dynaaminen konteksti ($h_t$ vs. $h_s$) | Ei                    | Kontekstipullonkaula ja kohdistus          |
| **Transformer** (2017)  | Enkooderi + dekooderi (attention + MLP)     | Self- ja cross-attention               | Kyllä                 | Rinnakkaistettavuus ja pitkät riippuvuudet |
| **GPT / BERT**          | Pelkkä dekooderi (GPT) tai enkooderi (BERT) | Vain self-attention                    | Kyllä                 | Generointi (GPT) tai ymmärtäminen (BERT)   |

Useimpiin taulukossa esiintyneisiin termeihin palataan jäljempänä, mutta taulukon lukemista saattaa helpottaa, kun hyväksyt, että alkuperäinen Transformer luopuu RNN-kerroksista kokonaan: sanajärjestys välitetään _positional encoding_ -koodauksella, ja konteksti kulkee enkooderin self-attentionin, dekooderin maskatun self-attentionin sekä niiden välisen cross-attentionin kautta. GPT ja BERT hyödyntävät vain toista puolikasta ilman cross-attentionia. Vaikka niiden koulutus on rinnakkaistettavissa, GPT generoi tekstiä inferenssissä yhä autoregressiivisesti token kerrallaan.

## Attention

On hyvä pohtia heti alkuun motivaatiota: miksi tarvitsemme attentionia? Olet tutustunut RNN:n kohdalla encoder-decoder-arkkitehtuuriin, jossa encoderin tehtävänä on tiivistää koko syötesekvenssi yhdeksi vektoriksi, joka sitten dekoodataan tulosteeksi. Tämän tiivistyksen tulisi sisältää ==kaikki oleennainen informaatio== syötteestä. [^ldl]

``` mermaid
graph LR
    A[Input Sequence] --> B[Encoder RNN]
    B --> C[Context Vector]
    C --> D[Decoder RNN]
    D --> E[Output Sequence]

    %% styling
    classDef orange fill:#F39C12,color:#000,stroke:#F39C12;
    class C orange;
```

Sanan kohdalla _embedding_ tai _context vector_ on jo Syväoppiminen I -kurssin harjoituksissa osoittautunut hyödylliseksi, viitaten siihen, että Zellig Harrisin _distribution hypothesis_-teorialla on paikkansa maailmassa. Entäpä kun pitää tiivistää kokonaisuus, joka on merkittävästi monimutkaisempi kuin yksittäinen sana (tai sanan osatekijä, wordpiece)? Tarkastellaan seuraavaa kaoottista virkettä:

> "Nimikirjassa oleva merkintä virantoimituksesta pidättämisestä on poistettava, jos virantoimituksesta pidättämistä koskeva päätös tai virantoimituksesta pidättämisen perusteena ollut irtisanominen tai virkasuhteen purkamista koskeva päätös kumotaan taikka virkamiehen virantoimituksesta pidättämisen syynä olleessa oikeudenkäynnissä ei ole todettu syyllistyneen rangaistavaan tekoon."
>
> — 1322/89, § 3 [^nimikirja]

Kykenetkö tulkitsemaan lauseen sisällön kertalukemalla vasemmalta oikealle, vai joudutko välillä palaamaan taaksepäin? Perinteinen RNN-pohjainen enkooderi-dekooderi-malli ja sen _context embedding_ ei välttämättä juuri edusta sitä, kuinka ihminen tulkitsee tekstikokonaisuuden. Ihminen esimerkiksi silmäilee edes-takaisin ja tulkitsee yksittäisten sanojen merkityksen kontekstin valossa. ==Attention voidaan nähdä tämän prosessin mimikointina==. [^ldl]

!!! tip

    Kyseinen lause on poimittu Kielikellon artikkelista, jossa käsitellään säädöskielen virke- ja lauserakenteen ongelmia. Käy kurkkaamassa, kuinka Kielikellon artikkelissa sama lause on selkeytetty listan avulla. [^kielikello]

Tavallisen, Syväoppiminen I -kurssilta tutun seq2seq RNN:n **kiinteän pituuden kontekstivektorista** tulee siis pullonkaula [^ml-algos-depth] [^llmfromscratch]. Attention-mekanismi tarjoaa tähän ratkaisuna **dynaamisen kontekstivektorin**, joka lasketaan uudestaan joka ikiselle dekooderin aika-askeleelle [^buildingaiagents]. Tällöin Attention Decoder voi itsenäisesti päättää, mihin se keskittää huomionsa dekoodatessaan käännöstä. Huomaa, että tämä vaihe (RNN + Attention) on edelleen RNN-pohjainen: se ratkaisee kontekstivektorin pullonkaulan ja kohdistuksen, mutta käsittelee sekvenssin yhä peräkkäin ilman rinnakkaistettavuutta.

> "In simple words, during translation, we have a context vector that is dynamically updated and tells us how much attention we should give to each part of the input sequence."
>
> — Raieli & Iuculano [^buildingaiagents]

![](../images/720_attention_unrolled.png)

**Kuva 1:** _Kuvassa näkyy vasemmalla enkooderi-RNN ja oikealla dekooderi-RNN (käytännössä usein LSTM tai GRU). Näiden välissä on attention-mekanismi, joka saa syötteenä kaikkien aika-askeleiden piilotetut tilat. Kullekin dekooderin aika-askeleelle lasketaan kohdistuspisteet (alignment scores), jotka kuvaavat sitä, kuinka hyvin dekooderin nykyinen tila vastaa kutakin enkooderin tilaa. Kohdistuspisteet voidaan laskea monella tavalla, joista yksi on pistetulo (dot product). Kosinisamankaltaisuus saadaan pistetulosta, jos vektorit normalisoidaan._ [^ldl]

#### Query, Key ja Value (Q, K, V)

Attention-mekanismissa käytetyt termit _Query_, _Key_ ja _Value_ on lainattu tiedonhaun ja tietokantojen maailmasta, joissa niitä käytetään informaation järjestämiseen ja hakemiseen. Kuten Géron kirjoittaa, nämä termit ovat modernin implementaation mukaisia termejä aiemmin esitellyille käsitteille (eli dekooderin nykyiselle piilotilalle $h_t$ sekä enkooderin piilotiloille $h_s$). [^geronpytorch]

``` python
def attention(QUERY, KEY, VALUE):
    # Calculate alignment scores (e.g., dot product)
    scores = np.dot(QUERY, KEY.T) # (1)!

    # Normalize scores to get attention weights
    attention_weights = softmax(scores)

    # Compute the attention vector as a weighted sum of values
    return np.dot(attention_weights, VALUE) # (2)!
```

1. Query on sama kuin $h_t$ dekooderin nykyisessä aika-askeleessa. Key on sama kuin $h_s$ enkooderin aika-askeleissa.
2. Value on $h_s$ enkooderin aika-askeleissa, aivan kuten Key, mutta se edustaa sitä informaatiota, jota dekooderi hyödyntää.

Intuition tasolla nämä kolme termiä voidaan ymmärtää seuraavasti:

- **Query (Kysely):** Vastaa tietokantahakua. [^llmfromscratch]
- **Key (Avain):** Toimii kuten tietokannan avain indeksoinnissa. Sekvenssin kaikilla jäsenillä on oma avain. [^llmfromscratch]
- **Value (Arvo):** Vastaa avain-arvo -parin varsinaista sisältöä tietokannassa. [^llmfromscratch]

Value edustaa siis haluttua informaatiota. Kun malli on avainten perusteella päätellyt, mitkä syötteen osat ovat olennaisimpia kyselylle, se hakee hyödynnettäväksi niitä vastaavat arvot. (BY-NC-ND) [^llmfromscratch]

![](../images/720_TransformerBlockSACross.svg)

**Kuva 2:** _Kuvassa näkyy Transformer-arkkitehtuurin **cross-attention** matriisimuodossa. Perusidea (dekooderin Query hakee tietoa enkooderin Key- ja Value-vektoreista) on sama kuin Kuvan 1 RNN + Attentionissa, mutta Transformerissa Q, K ja V lasketaan opittavilla lineaarisilla projektioilla dekooderin ja enkooderin representaatioista ($\mathbf{X}_{dec}$ ja $\mathbf{X}_{enc}$), ei suoraan RNN:n piilotiloista $h_t$ ja $h_s$. $N_e$ ja $N_d$ ovat enkooderin ja dekooderin sekvenssipituudet (tokenien määrät), ja $D$ on embedding-koko. Softmax ajetaan sarakekohtaisesti._ [^udlbook]

Transformerissa näillä kaikilla kolmella – Q, K, V – on erilaiset roolit, mutta niiden laskenta on samankaltaista: ne saadaan lineaarisella projektiolla syötteenä tulevista token-representaatioista (ensimmäisessä kerroksessa syöte-embeddingeistä). Tämä tarkoittaa, että vektorit muunnetaan kolmeen eri avaruuteen (Q, K ja V) käyttämällä kolmea erillistä opittavaa painomatriisia. Näin malli oppii erottamaan, miten se hakee tietoa (Q), miten se vertaa sitä syötteeseen (K) ja mitä tietoa se lopulta hyödyntää (V). [^transformers-def-guide]

## Transformer-arkkitehtuuri

Alkuperäisen Attention is All you Need -julkaisun transformer-arkkitehtuuri on pähkinänkuoressa [^ldl] [^attention2017] seuraavan luettelon mukainen:

-   Encoder-Decoder-arkkitehtuuri, jossa kaikki vuorovaikutus hoidetaan attention-mekanismeilla:
    - **multi-head self-attention** enkooderin ja (maskattuna) dekooderin sisällä, sekä
    - **encoder–decoder cross-attention** enkooderin ja dekooderin välillä.
-   Positionaalinen koodaus mallintaa sanajärjestystä.
-   Ei rekurrenssia (RNN/LSTM/GRU jää kokonaan pois), vaan koulutuksessa kaikki sekvenssin tokenit lasketaan rinnakkain.

Tutustutaan alla sen pariin merkittävimpään osatekijään otsikko kerrallaan. Jos kaipaat selkeää videomuotoista vastinetta, voit katsoa Qatarin yliopiston Tamer Elsayedin luentosarjaa [Deep Learning Fall 2024](https://www.youtube.com/playlist?list=PLRdABJkXXytCz19PsZ1PCQBKoZGV069k3) YouTubesta. Luennoissa 18-22 käydään läpi Transformer-arkkitehtuurin keskeiset osatekijät hieman eri sanoin kuin tässä materiaalissa. Kumpikin näistä nojaa kirjaan [Understading Deep Learning](https://udlbook.github.io/udlbook/), jonka pitäisi olla sinulle tuttu Syväoppiminen I -kurssilta.

### Self-Attention

Attention-mekanismin menestys on synnyttänyt useita variaatioita eri tappiofunktioita käyttäen. Näistä erityisesti _self-attention_ on merkittävä, sillä se poimii informaatiota suoraan syötteestä itsestään ilman tarvetta verrata sitä mihinkään ulkoiseen tietoon. [^buildingaiagents] Toisin kuin cross-attentionissa (jossa $Q$ tulee dekooderilta ja $K, V$ enkooderilta), self-attentionissa kaikki kolme ($Q, K, V$) lasketaan samasta sekvenssistä — enkooderi tarkastelee omaa syötettään ja dekooderi omaansa.

> "Self-attention is the key component of transformer architecture. A transformer is a Seq2Seq model that uses attention in the encoder as well as the decoder, thus eliminating the need for RNNs"
>
> — Smolyakov [^ml-algos-depth]

![](../images/720_TransformerBlockSA.svg)

**Kuva 3:** _Self-attention-mekanismissa sama sekvenssi toimii sekä queryn, keyn että valuen laskennan perustana. Toisin kuin Kuvan 2 cross-attentionissa, yksittäinen self-attention-kerros käsittelee siis vain yhtä sekvenssiä kerrallaan. (BY-NC-ND)_ [^udlbook]

Self-attentionin perusajatusta voidaan havainnollistaa kirjastometaforalla. Kuvittele, että etsit kirjastosta tietoa **Marsin kolonialisointia** käsittelevää esseetä varten (_Query_). Sinun ei tarvitse lukea jokaista hyllyssä olevaa kirjaa kannesta kanteen (_Value_) löytääksesi oikean teoksen. Sen sijaan selaat kirjojen selkämyksiä ja otsikoita (_Key_) löytääksesi ne, jotka vastaavat hakua. Toisin sanoen, self-attention on menetelmä, jonka avulla malli voi etsiä kontekstista juuri sen tiedon tai "edustuksen", jota se sillä hetkellä tarvitsee. [^buildingaiagents]

!!! danger

    Termien sekaannusvaara. ==Attention==-mekanismit mahdollistavat mallien keskittymisen eri osiin sekvenssejä, joita kutsutaan queryksi, keyksi ja valueksi. ==Self-attention== puolestaan viittaa erityisesti mekanismiin, jossa sama sekvenssi toimii queryn, keyn ja valuen laskennan perustana, mikä mahdollistaa sisäisten suhteiden ymmärtämisen sekvenssin sisällä. [^azure-book] ==Cross-attention== yhdistää kaksi eri sekvenssiä (esim. dekooderin Query hakee tietoa enkooderin Key- ja Value-vektoreista).

### Multi-Head Self-Attention

Jos kytket samaan inputtiin monta paralleelia self-attention blokkia, sinulla on **multi-head**-ratkaisu käsissäsi. Kullakin niistä on oma $Q$, $K$ ja $V$ matriisi ja kukin oppii omat painonsa. Lopuksi lähdöt ketjutetaan (engl. concatenate) ja yhdistetään taas kerran uudella lineaarisella projisiolla – eli tarvitaan uusia koulutettavia parametreja. Kurssikirjassa multi-headin merkitystä kuvataan näin: _"Multiple heads seem to be necessary to make self-attention work well. It has been speculated that they make the self-attention network more robust to bad initializations."_ [^udlbook]

Voita ja kumppanit tutkivat 2019 asiaa, ja päättelivät, että _"only a small subset of heads appear to be important for the translation task. Important heads have one or more interpretable functions in the model, including attending to adjacent
words and tracking specific syntactic relations._ [^voita2019]. Eli eri päät löytävät erilaisia tokeneiden välisiä kytköksiä, mutta kaikki niistä eivät ole välttämättä merkityksellisiä, joten mallin parametrikokoa voi pienentää _pruning_-tekniikalla: eli katkomalla päitä kuin Hercules Hydralta.

![](../images/720_TransformerBlock.svg)

**Kuva 4:** _Tähän mennessä vastaan tulleet osatekijät kun kytkee yhteen, ja ujuttaa väliin layer normalizationit regulaatoimaan, saamme kuvassa näkyvän transformer-blokin: multi-head self-attention, layer normalization, MLP sekä vielä yksi layer normalization. Näitä voi kytkeä peräkkäin samalla tavalla kuin vaikkapa aiemmin nähtyjä Conv2D-blokkeja. (BY-NC-ND) [^udlbook]_

Kuvassa 4 näkyy kaksi muutakin arkkitehtuurin kannalta olennaista yksityiskohtaa:

- **Residual-yhteydet (ohitusyhteydet):** Sekä attention- että MLP-lohkon yli kulkee nuoli, joka summaa lohkon syötteen suoraan sen ulostuloon ($x + \text{sublayer}(x)$). Tämä vastaa alkuperäisen artikkelin _Add & Norm_ -lohkon yhteenlaskua: se säilyttää alkuperäisen representaation ja varmistaa, että gradientit virtaavat vastavirtaan myös syvissä verkoissa.
- **Normalisointi (LayerNorm vs. RMSNorm):** LayerNorm normalisoi kunkin tokenin piirrevektorin vähentämällä sen keskiarvon ja jakamalla keskihajonnalla, mikä vakauttaa koulutusta. Modernit kielimallit (ja harjoituksen `microgpt`) korvaavat sen usein kevyemmällä **RMSNorm**-normalisoinnilla, joka jättää keskiarvon vähentämisen pois ja skaalaa vektorin pelkällä neliöllisellä keskiarvolla. Huomaa myös sijaintiero: alkuperäisessä artikkelissa normalisointi tehdään residual-summan jälkeen (**Post-Norm**, _Add & Norm_), kun taas uudemmissa GPT-toteutuksissa se tehdään tyypillisesti ennen alilohkoa (**Pre-Norm**).

Kuva 4 esittää yhden enkooderiblokin (ja kausaalisesti maskattuna myös decoder-only-mallin blokin). Alkuperäisen Encoder–Decoder Transformerin dekooderiblokissa on lisäksi masked multi-head self-attentionin ja MLP:n välissä kolmas alilohko, **encoder–decoder cross-attention**, joka yhdistää dekooderin enkooderin ulostuloon. Transformer-dekooderissa käytettävä ==masked== (kausaalinen) multi-head self-attention rajoittaa kunkin tokenin kiinnittämään huomiota vain itseensä ja aiempiin tokeneihin, ei tuleviin. Palaamme tähän alla GPT-mallin yhteydessä.

### Positional Encoding

Transformer-arkkitehtuurissa kaikki laskennat tehdään rinnakkain, paralleelisti, mikä ajaa siihen, että RNN:n sekvenssijärjestyksen tuoma sanajärjestys kadotetaan. Ongelma ratkaistaan lisäämällä _positional encoding_ kuhunkin embedding-vektoriin. Tämä encoding on vektori, joka ynnätään elementti elementiltä syötteeseen. Eli jos syötteen embedding on $e$ ja positionaalinen encoding on $p$, syötteen embedding muunnetaan $e' = e + p$. [^ldl] Tämän järjestystä kuvaavan vektorin voi joko oppia koulutuksessa tai laskea. Alkuperäisessä artikkelissa käytettiin laskukaavaa, joka hyödyntää sinin ja kosinin funktioita eri taajuuksilla. [^attention2017] Tämä kaava poikkeaa hieman parillisten ja parittomien indeksien osalta, mutta perusidea on sama: eri taajuuksilla olevat sinit ja kosinit luovat uniikkeja positionaalisia koodeja, jotka auttavat mallia erottamaan sanojen järjestyksen. Kaava on seuraava:

$$
element_{(pos, i)} = \begin{cases}
\sin\left(\frac{pos}{10000^{\frac{i}{d}}}\right) & \text{if } i \text{ is even} \\
\cos\left(\frac{pos}{10000^{\frac{i-1}{d}}}\right) & \text{if } i \text{ is odd}
\end{cases}
$$

Jossa:

- $pos$ on sanan paikka sekvenssissä (esim. 0, 1, 2, ...)
- $i$ on embedding-vektorin elementin indeksi (esim. 0, 1, 2, ...)
- $d$ on embedding-vektorin koko (esim. 512)

### Toiminta kokonaisuutena

3Blue1Brown on tehnyt sen verran hyvää työtä transformer-arkkitehtuurin kokonaisuuden toiminnasta, joten viiton sinut suoraan katsomaan hänen videotaan. Video on upotettu alle.

<iframe width="560" height="315" src="https://www.youtube.com/embed/eMlx5fFNoYc?si=998SG9QHp6ENmjuQ" title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>

**Video 1:** _3Blue1Brownin video, Attention in transformers, step-by-step | Deep Learning Chapter 6, selventää hyvin attention-mekanismia transformer-arkkitehtuurissa_

On äärimmäisen suositeltavaa katsoa myös soittolistan seuraava video, [How might LLMs store facts | Deep Learning Chapter 7](https://youtu.be/9-Jl0dxWQs8?si=1tflE3dKxDw7baCv), joka selventää, mihin (kenties) tieto tallentuu transformer-mallissa. Eli siis: kuinka malli kykenee jatkamaan lausetta, joka vaatii tosielämän faktatietoa, kuten _"Mika Häkkinen on kuuluisa urheilija lajissa..."_.

On syytä huomata, että vaikka Transformer ei sisällä rekurrentteja (takaisinkytkettyjä) tai konvoluutiokerroksia perinteisessä mielessä, dekooderi toimii tekstiä generoitaessa (inferenssissä) autoregressiivisesti – se tuottaa sanoja yksi kerrallaan ja syöttää edellisen tulosteen takaisin seuraavan askeleen syötteeksi. Koulutuksessa koko sekvenssi voidaan silti laskea rinnakkain. Autoregressiivinen generointi muistuttaa RNN:n takaisinkytkentää, mutta liittyy mallin käyttötapaan eikä itse arkkitehtuuriin: jokaisella askeleella malli katsoo attentionilla suoraan aiempia tokeneita (tai niiden KV-cachea) yhden tiivistetyn piilotilan päivittämisen sijaan. [^ldl]

Jos arkkitehtuuria vertaa konvoluutioverkkoihin, on kiintoisaa, että vaikka Transformer ei eksplisiittisesti hyödynnä konvoluutioita, self-attention-kerrokset oppivat käytännössä usein konvoluutiomaisia operaatioita painojen jakamisen kautta. Oleellinen ero kuitenkin on, että self-attention voi kohdistua mihin tahansa syötteen kohtaan, kun taas konvoluutio rajautuu vain ytimen (engl. _kernel_) kattamiin naapuripositioihin. [^ldl]

Lopulta tätä kokonaisuutta voi tiivistää siten, että alkuperäinen Transformer on yhä enkooderi-dekooderi-arkkitehtuuri (seq2seq), mutta rekurrenssin poistaminen erottaa sen RNN-pohjaisista malleista: koulutus voidaan rinnakkaistaa ja jokainen token pääsee self-attentionin avulla suoraan käsiksi kaikkiin muihin tokeneihin ilman peräkkäistä piilotilaketjua. Alkuperäisessä julkaisussa arkkitehtuuria käytettiin nimenomaan kääntämiseen, mutta Transformer suoriutuu myös muista tehtävästä. Pelkästään kielen käsittelyssä siitä löytyy muunnelmia, kuten GPT ja BERT. [^ldl]

## Arkkitehtuurin variaatiot

### GPT

GPT on OpenAI:n vuonna 2018 julkaisema malli, joka esiteltiin otsikolla _Improving Language Understanding by Generative Pre-Training_ [^gpt]. Malli on _decoder only_, eli jos katsot tyypillistä Encoder-Decoder-arkkitehtuurin kuvaajaa, GPT hyödyntää vain sen oikeaa puolta eli dekooderia. GPT:ssä _masked multi-head self-attention_ estää mallia “katsomasta tulevaisuuteen” koulutuksessa ja generoinnissa. Sen sijaan **encoder–decoder cross-attention** (eli “attention enkooderin yli”) puuttuu, koska enkooderia ei ole. Ekman muotoilee tämän näin:

> "One key difference when using the decoder as a standalone language model is that there is no need to include the attention layer that attends to the intermediate representation produced by the encoder, simply because the encoder does not exist."
>
> — Ekman [^ldl]

Termit _generative_ ja _pre-training_ ovat otsikossa paljon merkitsevät. Generative viittaa mallin ensisijaiseen tehtävään eli uuden tekstin generointiin (autocompletion). Pretrained viittaa siihen, että malli esikoulutetaan valtavalla datamäärällä ennustamaan seuraavaa tokenia, ja on oletus, että myöhemmin sille tehdään siirtovaikutuksena hienosäätöä (_fine tuning_). Tunnistat tämän esikoulutetun mallin esimerkiksi termistä _base_, kuten Poro2-mallissa [Llama-Poro-2-70B-base](https://huggingface.co/LumiOpen/Llama-Poro-2-70B-base). Tämä malli ei kuitenkaan ole kovin keskustelevainen. Ihmisohjeistusta noudattavan, hienosäädetyn mallin tunnistat tyypillisesti sanasta _instruct_, kuten Poro2-mallissa [Llama-Poro-2-70B-Instruct](https://huggingface.co/LumiOpen/Llama-Poro-2-70B-Instruct).

Jo aiemmin mainittu julkaisun Figure 1 [^gpt] paljastaa myös eri tehtävät, joihin GPT:tä tuunattiin. Tämä on hienosäätö siis tyypillinen _supervised learning_ koulutus. Malliin kiinnitetään uusi luokittelupää, aivan kuten konvoluutioverkkojen kanssa: alkuperäinen luokittelu sisältää `n_vocabulary`-kokoisen pään, uusi sisältää halutun tehtävän mukaisen määrän, ja hienosäädö voidaan kohdistaa halutulle määrälle kerroksia lopusta alkaen [^llmfromscratch]. Tehtävä määrittää siis lähtökerroksen sekä syötteen muodon. Esimerkiksi kahden lauseen samankaltaisuutta (similarity) tunnistava malli koulutettaan antamalla syötteeksi lauseet A ja B, jotka liitetään toisiinsa erikoismerkillä (esim. `[SEP]`). Tämä ajetaan kahdesti: `A [SEP] B` ja `B [SEP] A`. Näille kahdelle ennusteelle tehdään elementtikohtainen summa ja tulos syötetään jo aiemmin tutuksi tulleelle lineaariselle kerrokselle. Tekstin luokittelussa malli on sen sijaan hyvinkin samanlainen kuin vaikkapa kuvien suhteen konvoluutioverkko. Teksti syötetään sisään, ulos tulee transformerin tuottama embedding, joka syötetään lineaariselle kerrokselle, joka tuottaa luokittelutuloksen. [^gpt]

GPT:n voi siis tuunata tekemään erilaisia, summaratiivisia tehtäviä, mutta se on selkeästi omalla kotikentällään, kun haasteena on tekstin generointi. Näitä tekstin summarointitehtäviä varten löytyy toinen malli, BERT, joka istuu arkkitehtuuriltaan ensisijaisesti juuri näihin tehtäviin. Siitä lisää seuraavaksi.

### BERT

BERT-malliin kannattaa tutustua sen alkuperäisen _BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding_-julkaisun avulla. Malli on _encoder only_, päinvastoin kuin GPT, BERT hyödyntää vain tutun kuvaajan vasenta puoliskoa eli enkooderia. Termi _bidirectional_ on tärkeä, ja viittaa siihen, että attention kohdistuu sekä vasemmalle että oikealle puolelle syötettä. Koulutuksessa tämä olisi sinänsä haaste, että kukin sana _näkisi itsensä_. [^bert]

> "In order to train a deep bidirectional representation, we simply mask some percentage of the input tokens at random, and then predict those masked
> tokens. We refer to this procedure as a “masked LM” (MLM)"
>
> — Devlin et. al. [^bert]

BERT:n esikoulutus tehdään samanaikaisesti kahta eri haastetta käyttäen: MLM ja _next-sentence prediction_. Esikoulutettu malli osaa siis täyttää puuttuvia sanoja syötteestä tai kertoa, kuuluuko lause `B` lauseen `A` perään. [^ldl]

BERT hienosäädetään vastaavalla tavalla kuin GPT, mutta alkuperäisessä toteutetuksessa kaikki parametrit hienosäädetään: ei vain loppupäätä [^bert]. Kurssikirjan mukaan myös partial fine-tuning on kuitenkin myös vaihtoehto [^geronpytorch]. Hienosäätö on joka tapauksessa verrattain kevyt: _"Compared to pre-training, fine-tuning is relatively inexpensive. All of the results in the paper can be replicated in at most 1 hour on a single Cloud TPU, or a few hours on a GPU, starting from the exact same pre-trained model"_ [^bert]. Ennen BERT-mallia _transfer learning_ tyypillisesti tarkoitti NLP:n kontekstissa embeddingin käyttöä toisessa kontekstissa. Huomioi, että BERT on tosiaan _enkooderi_. Se siis _enkoodaa_ syötteen sisältämän merkityksen vektoriksi. Se tekee tämän yhdenaikaisesti ilman autoregressiota. BERT tuunataan usein tehtäviin kuten sentimenttianalyysi, roskapostiluokittelu, kahden syötelauseen yhteys toisiinsa (esim. väite pätee, ei päde, neutraali), Named Entity Recognition (NER), vastauksen erottaminen suuresta määrästä tekstiä tai muutoin tiivistää tekstiä. BERT ei siis ole suunniteltu tuottamaan tekstiä, vaan ymmärtämään sitä. [^ldl] Kaikkia tehtäviä yhdistää se, että ne erottavat informaatiota syötteestä, mutta eivät tuota uutta tekstiä.

On suositeltavaa tutustua esimerkiksi kurssikirjan [^geronpytorch] avulla siihen, kuinka DistilBERT on koulutettu _model distillation_ tekniikalla, jossa opettajamalli kouluttaa pienempää oppilasmallia. Tähän DistilBERT:iin olet jo ainakin nimen osalta törmännyt Syväoppiminen I -kurssilla. Toivon mukaan huomaat, että nyt sinulla on valmiudet ymmärtää mallin arkkitehtuuri ja koulutus, vaikka Syväoppiminen I:n alussa olisit ollut AI-ummikko.

!!! tip "Tulevaisuus?"

    Transformer-arkkitehtuuri dominoi kielimalleissa tällä hetkellä, mutta kehitys ei luonnollisesti pysähdy koskaan. Transformerit vaativat O(n^2) laskentaa kontekstin koon suhteen: jos nostat 200k tokenin kontekstin 400k:iin, laskenta nelinkertaistuu. KV-cache, joka säilöö $K$ ja $V$ vektorit per token, vaatii O(n) muistia, mikä johtaa herkästi kymmenien gigojen muistintarpeeseen. Näitä skaalautuushaasteita pyritään luonnollisesti ratkaista. Vaihtoehtoja on jo näköpiirissä, kuten Discord-yhteisöiden kehittämä [RWKV-7 "Goose" with Expressive Dynamic State Evolution](https://arxiv.org/abs/2503.14456) tai Googlen oma Transformer-haastaja [Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663).  RWKV-7:sta löytyy helppolukuinen artikkeli, joka on tosin maksumuurin takana: [A Discord Community Beat Meta’s LLaMA. The Secret? An Architecture From 1960](https://ai.gopubby.com/rwkv-7-beats-llama-3-2-rnn-constant-memory-46064bbf1f64).

## Mallien arviointi (Metriikat)

Tekstiä tuottavien tai kääntävien mallien laadun mittaaminen on vaikeampaa kuin luokittelun, sillä "oikeita" vastauksia voi olla useita, ja siksi yksinkertainen tarkkuusprosentti (accuracy) ei riitä – tai ei ole edes määriteltävissä. Ihminen voi arvioida tuotetun tekstin laatua käsin, mutta tämä on aikaa vievää ja subjektiivista. [^ml-q-ai] Joitakin suorituskykymittareita siis tarvitaan, mutta on ymmärrettävä, että ne eivät tulkitse laatua kuten ihminen. Huomaa myös, että alla esiteltävät Perplexity, BLEU ja ROUGE ovat arkkitehtuuririippumattomia: niitä käytetään yhtä lailla RNN/LSTM/GRU- kuin Transformer-malleille (BERTScore puolestaan hyödyntää Transformer-pohjaista BERT-mallia).

- **Ulkoiset (engl. extrinsic)**: Mittaavat mallin suorituskykyä todellisessa tehtävässä vertaamalla mallin tuottamaa tulosta ihmisen tuottamaan referenssiin. Esimerkkejä ovat BLEU, ROUGE ja BertSCORE.
- **Sisäiset (engl. intrinsic)**: Mittaavat mallin tuottaman tekstin sisäisten ominaisuuksien perusteella, ilman ulkoista sovellusta tai tehtävää. Tätä edustaa alla Perplexity.

Perplexity, sisäinen suorituskykymittari, voidaan rinnastaa luokittelussa käytettävään ristientropia-tappiofunktioon. Mitä matalampi perplexity, sitä vähemmän malli "hämmentyy" ennustaessaan seuraavaa sanaa. Se ei kuitenkaan suoraan kerro, kuinka hyvä malli on tuottamaan ihmismäistä tekstiä tietyssä tehtävässä.

Vastaavasti BLEU ja ROUGE ovat **ulkoisia mittareita**, jotka vertautuvat kuvantunnistuksen tarkkuusprosenttiin (accuracy). Ne mittaavat mallin suorituskykyä loppukäyttäjän näkökulmasta vertaamalla tulosta ihmisen tekemään mallivastaukseen. BLEU on luonteeltaan tarkkuuspainotteinen (precision) ja soveltuu hyvin konekäännösten arviointiin, kun taas ROUGE on saantipainotteinen (recall) ja on yleinen tiivistelmien laadun mittari. Vaikka mallia koulutetaan minimoimaan perplexityä (tai tappiofunktiota), lopullinen tavoite on usein maksimoida nämä ulkoiset laatumittarit. [^ml-q-ai]

### Perplexity

Perplexity on sukua koulutuksen aikana minimoitavaan ristientropiaan (cross-entropy). Käytännössä se mittaa mallin epävarmuutta. Toisin päin sanottuna: se mittaa, kuinka yllättynyt (engl. _surprised_ tai.. wait for it.. _perplexed_) malli on nähdessään oikean sanan. [^transformers-def-guide] Se on IBM:n tutkijoiden vuonna 1977 julkaisema mittari, mutta: _"Perplexity remains a primary benchmark to this day and is a popular metric for evaluating sequential neural networks (including the GPT family of models)."_ [^comet]

Matemaattisesti perplexity lasketaan ennustettujen todennäköisyyksien perusteella ja normalisoidaan lauseen pituudella. Jos malli antaa oikeille sanoille korkeita todennäköisyyksiä, perplexity on matala (lähellä ykköstä). Kaava sille on seuraava: [^ml-q-ai]

$$
Perplexity(s) = 2^{-\frac{1}{N} \log_2 p(s)}
$$

...jossa $s$ on syötesekvenssi, $N$ on sekvenssin pituus ja $p(s)$ on mallin ennustama todennäköisyys sekvenssille. Tuo kaava ei paljasta, kuinka mallin ennustama todennäköisyys sekvenssille itsessään lasketaan. Se on:

$$
p(s) = \prod_{i=1}^{N} P(w_i | w_1, w_2, ..., w_{i-1})
$$

Eli lause `s = "Pizza may be life"` voidaan purkaa sanoiksi `w_1 = "Pizza"`, `w_2 = "may"`, `w_3 = "be"` ja `w_4 = "life"`. Malli ennustaa todennäköisyyden jokaiselle sanalle, ottaen huomioon kaikki aiemmat sanat. Eli siis:

$$
\begin{align*}
P(w_1 | \text{start}) & = P(\text{"Pizza"} | \text{start}) \\
P(w_2 | w_1) & = P(\text{"may"} | \text{"Pizza"}) \\
P(w_3 | w_1, w_2) & = P(\text{"be"} | \text{"Pizza"}, \text{"may"}) \\
P(w_4 | w_1, w_2, w_3) & = P(\text{"life"} | \text{"Pizza"}, \text{"may"}, \text{"be"})
\end{align*}
$$

Nämä todennäköisyydet saadaan mallin outputista (softmax). Merkintä `P(word|context)`, joka esiintyy Hugging Facen [Perplexity of fixed-length models](https://huggingface.co/docs/transformers/en/perplexity)-dokumentissa, muistuttanee sinua Naive Bayes -mallin todennäköisyyslausekkeista, kuten myös _epävarmuus_ tai _entropia_. Perplexity on siis eräänlainen "käänteinen" todennäköisyys, joka mittaa mallin epävarmuutta ennustuksistaan.

Suosittelen tutustumaan Machine Learning Q and AI -kirjan repositoriosta löytyvään [perplexity.ipynb](https://github.com/rasbt/MachineLearning-QandAI-book/blob/main/supplementary/q19-evaluation-llms/perplexity.ipynb)-tiedostoon, jossa on esimerkkejä siitä, kuinka perplexity lasketaan käytännössä. [^ml-q-ai]. Jos haluat selkeästi kommentoidun koodiesimerkin, katso Cometin blogilta [Perplexity for LLM Evaluation](https://www.comet.com/site/blog/perplexity-for-llm-evaluation/).

### BLEU

BLEU (Bilingual Evaluation Understudy) on kenties tunnetuin ja laajimmin käytetty mittari konekäännösten laadun arviointiin. Sitä hyödyntävät lähes kaikki kielen kääntämiseen kykenevät kielimallit, mukaan lukien OpenAI:n Whisper ja GPT-mallit. Menetelmä perustuu vertailuun: mallin tuottamaa tekstiä verrataan ihmisen tekemään referenssikäännökseen. Käytännössä BLEU mittaa sanastollista päällekkäisyyttä laskemalla tarkkuutta (precision) eli sitä, kuinka moni mallin tuottama sana tai sanajono (n-grammi) esiintyy myös referenssit tekstissä [^ml-q-ai]. Sen kaava on:

$$
\begin{align*}
BP & = \begin{cases}
1 & \text{if } c > r \\
e^{(1 - \frac{r}{c})} & \text{if } c \leq r
\end{cases} \\
BLEU & = BP \cdot \exp\left( \sum_{n=1}^{N} w_n \log p_n \right)
\end{align*}
$$

...jossa:

- $c$ on mallin tuottaman tekstin pituus
- $r$ on referenssitekstin pituus
- $N$ on n-grammin range (usein 4-grammi)
- $w_n$ on painoarvo n-grammille (usein tasapainotettu, eli $w_n = \frac{1}{N}$)
- $p_n$ on `correct_n-grams / tota_n_grams` eli mallin tuottamien n-grammien tarkkuus

Alla Pekka Huttusen aiemmasta kurssitoteutuksesta lainattu esimerkki:

- Original: Rakastan oppia uusia asioita tekoälystä.
- Reference: I love to learn new things about AI.
- Candidate 1: ==I love== love ==new== ==AI.==
- Candidate 2: ==I love to learn== ride a bike ==.==
- Candidate 3: ==I love== learning ==about== artificial intelligence ==.==

!!! info

Lukuohje: keltaisella korostetut osat ovat n-grammeja, jotka esiintyvät referenssissä. Ensimmäisen lauseen toista `love`-sanaa ei lasketa, koska se on jo laskettu ensimmäisen `love`-sanan kohdalla. Täten `len(I, love, new, AI, .`) on 5 ja `len(Candidate_1)` on 6, joten 1-grammien tarkkuus on 5/6.

| Metric     | Candidate 1 | Candidate 2 | Candidate 3 |
| ---------- | ----------- | ----------- | ----------- |
| 1-grams    | 5/6         | 5/8         | 4/7         |
| 2-grams    | 2/5         | 3/7         | 1/6         |
| 3-grams    | 0/4         | 2/6         | 0/5         |
| 4-grams    | 0/3         | 1/5         | 0/4         |
| length $c$ | 6           | 8           | 7           |

??? "Tarkemmat laskelmat (klikkaa auki)"

    Alla vielä laskennat:

    **Candidate 1**

    $$
    \begin{align*}
    BP & = e^{(1 - \frac{9}{6})} = 0.6065 \\
    BLEU & = 0.6065 \cdot \exp\left( \frac{1}{4} (\log \frac{5}{6} + \log \frac{2}{5} + \log \frac{0}{4} + \log \frac{0}{3}) \right) \\
    BLEU & = 0.6065 \cdot \exp\left( -0.1823 - 0.9162 - \infty - \infty \right) \\
    BLEU & = 0.6065 \cdot 0 = 0
    \end{align*}
    $$

    **Candidate 2**

    $$
    \begin{align*}
    BP & = e^{(1 - \frac{9}{8})} = 0.8825 \\
    BLEU & = 0.8825 \cdot \exp\left( \frac{1}{4} (\log \frac{5}{8} + \log \frac{3}{7} + \log \frac{2}{6} + \log \frac{1}{5}) \right) \\
    BLEU & = 0.8825 \cdot \exp\left(\frac{1}{4} (-0.4700 - 0.8472 -1.0986 - 1.6094) \right) \\
    BLEU & = 0.8825 \cdot 0.3655 = 0.323
    \end{align*}
    $$

    **Candidate 3**

    $$
    \begin{align*}
    BP & = e^{(1 - \frac{9}{7})} = 0.7515 \\
    BLEU & = 0.7515 \cdot \exp\left( \frac{1}{4} (\log \frac{4}{7} + \log \frac{1}{6} - \infty - \infty) \right) \\
    BLEU & = 0.7515 \cdot 0 = 0
    \end{align*}
    $$

Kyseessä on merkkijonojen vertailuun perustuva mittari. Se ei ymmärrä sanojen merkityksiä tai kielioppia. Esimerkiksi synonyymien käyttö tai sanajärjestyksen muutos voi laskea pisteitä, vaikka käännös olisi sisällöllisesti oikein. Toisaalta merkitykseltään väärä lause voi saada korkeat pisteet, jos se sisältää oikeat sanat. [^ml-q-ai]

Nykykäsityksen mukaan BLEU onkin hyödyllinen työkalu ensisijaisesti mallin kehityksen seurantaan (model selection) koulutuksen aikana, jossa se toimii sujuvuuden indikaattorina. Lopulliseen laadunvarmistukseen (model evaluation) tai virheiden etsintään se ei sovellu yhtä hyvin, ja nykyään sen rinnalle tai tilalle on noussut kehittyneempiä vaihtoehtoja, kuten METEOR ja COMET.[^ml-q-ai].

Aivan kuten Perplexity, myös BLEU:n käytöstä löytyy [bleu.ipynb](https://github.com/rasbt/MachineLearning-QandAI-book/blob/main/supplementary/q19-evaluation-llms/bleu.ipynb)-tiedostosta lisätietoa aiemmin mainitun kirjan reposta.

### ROUGE

Siinä missä BLEU soveltuu konekäännösten arviointiin, ROUGE-mittari on omiaan tekstitiivistelmien laadun mittaamiseen. Mittareissa on paljon samaa, mutta niiden näkökulma on käänteinen: BLEU painottaa tarkkuutta (precision), ROUGE painottaa herkkyyyttä (recall). Nykyaikaiset ROUGE-toteutukset tosin laskevat usein näiden molempien harmonisen keskiarvon eli F1-arvon. [^ml-q-ai] Tämä on helpoin esitellä esimerkin avulla, jossa on tiivistetty elokuva Her (2013) yhteen lauseeseen:

``` python
# A human reference and a candidate summary
reference = "a solitary man builds an intimate relationship with artificially intelligent OS".split()
candidate = "OS falls in love with an artificially intelligent man".split()

# Recall
recall = sum([1 for word in reference if word in candidate]) / len(reference)
# ['man', 'an', 'with', 'artificially', 'intelligent', 'OS']
# == 6 / 11

# Precision
precision = sum([1 for word in candidate if word in reference]) / len(candidate)
# ['OS', 'with', 'an', 'artificially', 'intelligent', 'man']
# == 6 / 9

f1 = 2 * (precision * recall) / (precision + recall)
#  = 2 * (      6/9 * 6/11  ) / (      6/9 + 6/11  )
#  = 3/5
#  = 60 %
```

ROUGE-mittarista on olemassa useita eri variantteja, joista yleisimmät ovat:

- **ROUGE-N**: Mittaa n-grammien (esim. yksittäisten sanojen tai sanaparien) päällekkäisyyttä tuotetun tekstin ja referenssin välillä. Yllä oleva esimerkki on ROUGE-1.
- **ROUGE-L**: Etsii pisintä yhteistä alisekvenssiä (Longest Common Subsequence), mikä huomioi sanojen oikean järjestyksen, vaikka niiden välissä olisi muita sanoja. (`entten tentten ____ __ ____ teelika __ mentten`)
- **ROUGE-S**: Tarkastelee niin sanottuja skip-bigrammeja eli sanapareja, joiden välissä voi olla vaihteleva määrä muita sanoja (`enttten ___ __ ____ ____ tentten)`.

ROUGE, aivan kuten BLEU, ei ymmärrä synonyymejä tai parafraaseja. Merkitykseltään täysin oikea mutta eri sanoilla muotoiltu tiivistelmä voi saada epäreilun huonot pisteet – tai päin vastoin. Puutteistaan huolimatta ROUGE on edelleen alan standardityökalu: _"However, it’s still worth knowing about ROUGE since, according to a study, all papers introducing new summarization models at computational linguistics conferences in 2021 used it, and 69 percent of those papers used only ROUGE."_ [^ml-q-ai]

### BERTScore

Toisin kuin merkkijonojen täsmälliseen vastaavuuteen perustuvat mittarit – kuten BLEU ja ROUGE – BERTScore hyödyntää aiemmin mainitun BERT-mallin tuottamia embeddings-vektoreita. Tämä tekee siitä huomattavasti paremman tunnistamaan semanttista samankaltaisuutta. Metriikka voi siis pärjätä tilanteissa, joissa sama asia ilmaistaan eri sanoilla. [^ml-q-ai]

BERTScoren laskenta etenee seuraavasti:

1. Aja `candidate = LLM(input)` (ja etsi `reference`, joka on ihmisen tuottama)
2. Aja `cand = BERT(tokenize(candidate))` ja `ref = BERT(tokenize(reference))` saadaksesi tokenien embedding-vektorit.
3. Lasketaan `cosine_similarity(cand[i], ref[j])` jokaiselle kandidaattitekstin tokenille `i` ja referenssitekstin tokenille `j` eli _pairwise cosine similarity_ -matriisi.
4. Kohdistetaan jokainen `cand`-token siihen `ref`-tokeniin, jonka kanssa kosinisamankaltaisuus on suurin.
5. Lasketaan näiden parhaiden samankaltaisuuspisteiden keskiarvo (tai F1-score), joka antaa lopullisen BERTScore-pisteen.
6. (Vaihtoehtoisesti) lopuksi otetaan huomioon _importance weighting_ eli painotetaan pisteitä tokenien tärkeyden mukaan, joka voidaan määritellä inverse document frequency (IDF) -arvoilla.

Prosessi on kuvattu alkuperäisen julkaisun _Figure 1_-kuvassa. Kannattaa käydä tutustumassa kyseiseen konferenssipaperiin: [BERTScore: Evaluating Text Generation with BERT](https://arxiv.org/abs/1904.09675). Sanomatta lienee selvää, että BERTscore on laskennallisesti raskaampi kuin perinteiset mittarit. Se vaatii kokonaisen neuroverkkomallin ajamista arvioinnin aikana. BERTscore ei ole täydellinen, ja sen rinnalla on suositeltavaa käyttää myös ihmisen tekemää laadunarviointia. [^ml-q-ai]

### Muut benchmark-tyyppiset metriikat

Muita, monimutkaisempia _benchmark-tyylisiä_ (eli mallien vertailuun soveltuvia testejä) löytyy lisäksi useita. Näitä on listattu esimerkiksi Wikipedian [Language Model Benchmark](https://en.wikipedia.org/wiki/Language_model_benchmark)-artikkelissa. Yksi kirjoitushetkellä hyvinkin tuore vertailuanalyysiin soveltuva kysymyspatteristo on [Humanity's Last Exam](https://lastexam.ai/), joka on merkittävästi vaikeampi kielimalleille kuin GPQA (Graduate-level Google-Proof Q&A) tai MMLU (Massive Multitask Language Understanding).

## Työvaiheet

Tämän viikon Marimo-notebookit löytyvät kurssin repositoriosta hakemistosta [gh:sourander/syvaoppiminen-2/notebooks](https://github.com/sourander/syvaoppiminen-2/tree/main/notebooks). Notebookit käyttävät inline-riippuvuuksia, joten niille ei tarvita erillistä `pyproject.toml`-tiedostoa. Lataa tiedostot valitsemaasi hakemistoon tämän kurssin repositorion sisälle. Tämän jälkeen voit käynnistää ne suoraan `notebooks/`-hakemistosta komennolla:

``` bash title="Oma kone"
cd to/the/directory/where/file/is
uvx marimo edit --sandbox 620_microgpt.py
```

Varsinaista videotehtävää varten sinun tulee perehtyä vähintään **microGPT**-notebookiin (`620_microgpt.py`). Kaksi muuta notebookia (`621_perplexity.py` ja `622_nn_translation.py`) ovat valinnaisia, aihetta syventäviä harjoituksia.

### 1. microGPT

Tämä notebook on saanut innoitteensa Sumit Pandey:n Medium-artikkelista [Andrej Karpathy Just Built an Entire GPT in 243 Lines of Python](https://www.towardsdeeplearning.com/andrej-karpathy-just-built-an-entire-gpt-in-243-lines-of-python-7d66cfdfa301) sekä tietenkin itse toteutuksesta, johon Pandey viittaa. Tämä toteutus löytyy GitHub Gist-palvelusta [gist:karpathy/microgpt.py](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95) lähdekoodina ja GitHub Pages -sivuna [karpathy.github.io](https://karpathy.github.io/2026/02/12/microgpt/) oppimateriaalimuotoisena kokonaisuutena.

1. Silmäile `data/etunimet.txt`-tiedostoa, jotta ymmärrät, millaista dataa mallille syötetään. Tiedosto sisältää noin 2 000 suomalaista etunimeä (yleisyysjärjestyksessä 999 miesten etunimeä ja 999 naisten etunimeä). Tiedoston alussa on tekijänoikeusmerkintä ja tieto siitä, mistä alkuperäinen data löytyy.
2. Aja `620_microgpt.py`-tiedosto ja tutustu sen sisältöön.

Tarvitsemasi komento on:

``` bash
uvx marimo edit --sandbox 620_microgpt.py
```

Toivon mukaan tunnistat, että materiaalissa vilisee tuttuja käsitteitä Syväoppiminen I:n ensimmäisistä luennoista tähän viikkoon asti. On suositeltavaa kurkata viime viikon ViT-mallia tuorein silmin, kun olet hieman tutustunut transformer-arkkitehtuurin sielunelämään.

Jos pelkkä Python alkaa tökkiä, voit tutustua myös Harvardin vastineeseen [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/), joka on toteutettu PyTorchilla ja kommentoitu vastaavalla tavalla (mutta kuvien kera). Myös Polo Clubin visuaalinen [Transformer Explained](https://poloclub.github.io/transformer-explainer/) voi auttaa hahmottamaan arkkitehtuuria erityisesti QKV-matriisien osalta. Toinen vastaava visualisointi on Benjamin Bycroftin [LLM Visualization](https://bbycroft.net/llm).

!!! tip

    Tämä Notebook on kurssin videoitavan tehtävän pihvi. Lue tehtävänanto ihmeessä tässä välissä! Tehtävässä mainittu tekninen haastattelu on suomeksi, joten voi olla hyvä dokumentoida Notebook suomeksi. Saat esimerkiksi poistaa opettajan kommentit ja korvata ne sinun suuhusi istuvilla, suomenkielisillä selostuksilla, jotka auttavat sinua saamaan terminologian kuntoon haastattelun aikana. Saat myös lisätä uusia koodisoluja, jotka auttavat sinua selittämään mallin toimintaa.

    Notebook on nyt sinun Notebook; annettu tiedosto on vain pohja, josta kehität omasi.

### 2. Perplexity (valinnainen)

Aja tiedosto `621_perplexity.py` (ks. komento edellisestä työvaiheesta). Kyseessä on **Transformers - The Definitive Guide** -kirjan [^transformers-def-guide] esimerkki, joka on toteutettu PyTorchilla. Koodi on muutoin samaa, mutta se on saatettu yhteen suomen kielen kanssa. Tutustu koodiin ja käytä sitä leikkikenttänä. Lopussa on soluja, jotka sallivat sinun selvittää jonkin keksimäsi lauseen PPL-arvon, näin:

``` python
Perplexity("Ainola on säveltäjä Jean Sibeliuksen ja hänen puolisonsa Aino Sibeliuksen asuintalo, joka on vuodesta 1974 alkaen toiminut kotimuseona")
```

Lause on lainaus [Ainola](https://fi.wikipedia.org/wiki/Ainola)-artikkelista suomenkielisestä Wikipediasta. Wikipediaa on käytetty yhtenä lähteenä käyttämämme mallin `LumiOpen/Viking-7B` koulutuksessa. Huomaa, että mallin ajaminen GPU:lla vaatii noin 16 GB VRAM:ia. CPU:lla ajettaessa et saa Out Of Memory -varoituksia, mutta malli on toki hieman hidas.

### 3. Transformers kääntäjänä (valinnainen)

Tutustu `622_nn_translation.py`-tiedostoon. Tämä on muokattu versio NVIDIA:n Learning Deep Learning -kirjan (ja videosarjan) esimerkistä. Tehtävässä koulutetaan Encoder-Decoder Transformer -malli kääntämään yhdestä kielestä toiseen.

Harjoituksessa käytettävää käännösaineistoa (`fin.txt`) ei ole mukana kurssin repositoriossa tiedoston koon ja mahdollisten tekijänoikeussyiden vuoksi, joten sinun tulee ladata se itse ennen notebookin ajamista. Tähän menee korkeintaan minuutti:

1. Siirry sivulle [https://www.manythings.org/anki/](https://www.manythings.org/anki/).
2. Lataa aineisto **Finnish - English `fin-eng.zip` (73604)**, joka lataa `fin-eng.zip`-tiedoston.
3. Pura `fin-eng.zip`-paketti, josta saat `fin.txt`-tiedoston (73 604 tabulaattorilla eroteltua englanti–suomi-lauseparia).
4. Sijoita `fin.txt` notebookista nähden relatiiviseen polkuun `data/fin.txt`.

20 epookin koulutus kesti opettajan Macbook:lla noin 12.5 minuuttia. Huomaa, että MPS ei ole tuettu, joten koulutus tapahtui CPU:lla. Ubuntu-koneella meni noin 1.5 minuuttia GPU:lla.

## Videolla esitettävä

Tällä viikolla nauhoitat videon, jossa esittelet Transformer-arkkitehtuurin toiminnan. Kuviteltu tilanne on, että olet teknisessä (työ)haastattelussa. Haastattelija avaa eteesi alkuperäisen [Attention is All You Need](https://arxiv.org/abs/1706.03762) -artikkelin arkkitehtuurikuvaajan (_Figure 1_). Lisäksi sinulle on jaettu etukäteen materiaalina Marimo Notebook (`620_microgpt.py`). Sinulla on ollut päiviä aikaa tutustua materiaaleihin ja valmistella mahdollinen jalostettu Notebook ja/tai PowerPoint esitys; et voi siis kohdella niitä uutena tietona, vaan sinun tulee osata keskustella aiheesta omin sanoinesi, materiaalin tuntien.

Huomaa, että saat viitata myös muihin lähteisiin, kuten GPT:n alkuperäiseen julkaisuun [^gpt], BERT:iin [^bert] tai muihin lähteisiin.

Sinun tulee selittää Notebookin ja sitä täydentävien lähteiden avulla **Attention is All You Need** -artikkelin kuvaajassa 1 näkyvä arkkitehtuuri ja siihen liittyvä GPT-mallin toiminta siten, kuin se on Karpathyn koodissa toteutettu (**Decoder-only**):

1.  **Transformer-arkkitehtuurin yleiskuva (_Figure 1_):**

    - Esittele artikkelin kuvaajan avulla Encoder-Decoder-arkkitehtuurin keskeiset osat.
    - Kerro lyhyesti, miten ja miksi Transformer ratkaisee RNN-mallien ongelmia.
    - Pohdi lyhyesti: kuvaajassa lukee `Nx` sekä enkooderissa että dekooderissa — täytyykö kerrosmäärän olla sama molemmilla puolilla, vai voisiko merkintä olla `Nx` ja `Mx`? Perustele vastauksesi.
    - Osoita kuvaajasta, mitä osia GPT-malli käyttää ja mitkä puuttuvat GPT-mallista.

2.  **Koodin ja kuvaajan kytkeminen toisiinsa (`620_microgpt.py`):**

    -   Muokkaa Notebookista sinun näköinen (tai tee jopa kokonaan uusi Karpathyn koodin pohjalta).  
    -   Aja Notebook läpi. Sen tulee toimia ilman virheitä.
    -   Käy `gpt()`-funktio läpi ==yhden tokenin== (tässä harjoituksessa yksittäisen merkin) matkana alusta loppuun ja osoita vastaavat kohdat artikkelin arkkitehtuurikuvaajasta (apuna notebookin lopun Mermaid-kaavio). Pysy konseptien ja intuition tasolla. Riittää, että osaat selittää omin sanoin, mitä kukin vaihe tekee ja miksi se on mukana:
        - **Syötteen esitys (`wte`, `wpe`):** Miten token ja sen sijainti muutetaan luvuiksi, ja miksi sijaintitieto tarvitaan?
        - **Attention-lohko (Q, K, V ja _multi-head_):** Mikä on Queryn, Keyn ja Valuen idea intuition tasolla (esim. hakumetaforalla), miksi päitä on useita ja miksi malli saa katsoa vain aiempia tokeneita?
        - **MLP-lohko (_Feed Forward_):** Mikä rooli tällä lohkolla on attentionin jälkeen (esim. tiedon jalostaminen / laajennus ja tiivistys)?
        - **Vakautus (`rmsnorm` ja `x_residual`):** Miksi arvoja normalisoidaan ja miksi lohkon syöte summataan takaisin ulostuloon (_Add & Norm_)?
        - **Ennuste (`lm_head` ja `softmax`):** Miten lopputuloksesta saadaan todennäköisyydet seuraavalle tokenille?

    !!! tip "Odotettu syvyystaso"

        Sinun **ei tarvitse** johtaa matemaattisia kaavoja, selittää matriisikertolaskuja rivi riviltä tai vertailla `rmsnorm`- ja `LayerNorm`-kaavoja. Hyvä vastaus teknisessä haastattelussa osoittaa, että ymmärrät kokonaisuuden, osaat näyttää koodista oikeat lohkot ja pystyt kertomaan omin sanoin, miksi kukin palikka tarvitaan.

    !!! warning

        Huomaa, että kyseessä on tekninen haastattelu. Haastattelija ei halua tietää, osaatko lukea suoraan paperista tekoälyn kirjoittamaa tekstiä. Häntä kiinnostaa sinun omin sanoin etenevä selostus siten, että ruudulla näkyy selostukseen liittyvä koodi ja kuvaajat! Tekoälyn käyttö tehtävän tekemisessä on sallittua ja jopa suotavaa, mutta varmista, että videolle puhumasi teksti tulee sinulta itseltäsi.

3.  **Koulutus ja autoregressiivinen generointi:**

    - Selitä lyhyesti koulutussilmukan perusidea (seuraavan tokenin ennustaminen, cross-entropy-tappio, autograd) sekä autoregressiivinen inferenssi (`block_size`-konteksti-ikkuna ja `temperature`).
    - Aja inferenssiin liittyviä soluja tukemaan, kuinka inferenssi toimii käytännössä.

4.  **(Valinnainen) Perplexity ja kääntäjä**

    Jos tutustuit valinnaisiin tehtäviin 2 ja 3, voit esitellä löydökset videon lopussa.

Kokonaisuutena videosta tulee ilmetä, että ymmärrät Transformer-arkkitehtuurin ja Decoder-only GPT-mallin keskeiset mekanismit sekä osaat kytkeä teorian ja artikkelin arkkitehtuurikuvaajan suoraan toimivaan kooditoteutukseen.

## Lähteet

[^attention2017]: Vaswani, A. et. al. _Attention is All You Need_. 2017. https://arxiv.org/abs/1706.03762
[^llmfromscratch]: Raschka, S. _Build a Large Language Model (From Scratch)_. Manning. 2024.
[^buildingaiagents]: Raieli, S. & Iuculano, G. _Building AI Agents with LLMs, RAG, and Knowledge Graphs_. Packt. 2025.
[^dlwithpython]: Watson, M & Chollet, F. _Deep Learning with Python, Third Edition_. Manning. 2025.
[^ldl]: Ekman, M. _Learning Deep Learning: Theory and Practice of Neural Networks, Computer Vision, NLP, and Transformers using TensorFlow_. Addison-Wesley. 2025.
[^nimikirja]: 1322/1989. _Nimikirjan pitäminen eräistä henkilöstöryhmistä_. https://www.finlex.fi/fi/lainsaadanto/1989/1322
[^kielikello]: Virtaniemi, A. _Kiiloja ja sokkeloita. Säädöskielen virke- ja lauserakenteen ongelmia_. 1992. https://kielikello.fi/kiiloja-ja-sokkeloita-saadoskielen-virke-ja-lauserakenteen-ongelmia/
[^ml-algos-depth]: Smolyakov, V. _Machine Learning Algorithms in Depth_. Manning. 2025.
[^geronpytorch]: Géron, A. _Hands-On Machine Learning with Scikit-Learn and PyTorch_. O'Reilly. 2025.
[^udlbook]: Prince, S. _Understanding Deep Learning_. The MIT Press. 2023. https://udlbook.github.io/udlbook/
[^transformers-def-guide]: Koenigstein, N. _Transformers: The Definitive Guide_. O'Reilly. 2026.
[^azure-book]: Esposito, F. _Programming Large Language Models with Azure Open AI: Conversational programming and prompt engineering with LLMs_. Microsoft Press. 2024.
[^voita2019]: Voita, E. et. al. _Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned_. 2019. https://arxiv.org/abs/1905.09418
[^gpt]: Radford, A. et. al. _Improving Language Understanding by Generative Pre-Training_. 2018. https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf
[^bert]: Devlin, J. et. al. _BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding_. 2019. https://arxiv.org/abs/1810.04805
[^ml-q-ai]: Raschka, S. _Machine Learning Q and AI_. No Starch Press. 2024.
[^comet]: Morgan, A. _Perplexity for LLM Evaluation_. 2024. https://www.comet.com/site/blog/perplexity-for-llm-evaluation/
