package studio.hypercut.remote;

import android.app.*;
import android.content.*;
import android.graphics.Color;
import android.net.Uri;
import android.os.*;
import android.view.*;
import android.webkit.*;
import android.widget.*;
import java.util.Objects;

/** Native connection and transfer controls around the host's mobile timeline. */
public final class Editor extends Activity {
    private WebView editor;
    private Uri origin;
    private ValueCallback<Uri[]> pending;
    private LinearLayout column;
    public void onCreate(Bundle state){
        super.onCreate(state);
        column=new LinearLayout(this);
        column.setOrientation(LinearLayout.VERTICAL);
        column.setBackgroundColor(Color.rgb(13,15,18));
        column.setOnApplyWindowInsetsListener((v,i)->{
            v.setPadding(i.getSystemWindowInsetLeft(),i.getSystemWindowInsetTop(),i.getSystemWindowInsetRight(),i.getSystemWindowInsetBottom());
            return i;
        });
        setContentView(column);
        connect();
    }
    private boolean allowed(Uri url){
        return origin!=null && Objects.equals(url.getScheme(),origin.getScheme()) &&
          Objects.equals(url.getHost(),origin.getHost()) && url.getPort()==origin.getPort() && url.getUserInfo()==null;
    }
    private void connect(){
        column.removeAllViews();
        if(editor!=null){editor.destroy();editor=null;}
        int p=(int)(24*getResources().getDisplayMetrics().density);
        LinearLayout form=new LinearLayout(this);
        form.setOrientation(LinearLayout.VERTICAL);
        form.setPadding(p,p,p,p);
        column.addView(form);
        TextView brand=new TextView(this);
        brand.setText("HyperCut  /  AI STUDIO");brand.setTextSize(24);brand.setTextColor(Color.rgb(129,242,195));
        form.addView(brand);
        TextView hint=new TextView(this);
        hint.setText("\nStart mobile mode on the PC and enter its address. Use HTTP only on trusted private Wi-Fi. The PC renders your edits.\n");
        form.addView(hint);
        EditText host=new EditText(this);
        host.setSingleLine();host.setHint("http://192.168.1.20:8765");
        host.setText(getPreferences(0).getString("host",""));form.addView(host);
        Button open=new Button(this);open.setText("Connect to studio");form.addView(open);
        open.setOnClickListener(v->{
            Uri url=Uri.parse(host.getText().toString().trim());
            String name=url.getHost();
            if(name==null || url.getUserInfo()!=null || !("https".equals(url.getScheme()) ||
               ("http".equals(url.getScheme()) && name.matches("(10\\.[0-9]+|192\\.168|172\\.(1[6-9]|2[0-9]|3[01]))\\.[0-9]+\\.[0-9]+")))){
                host.setError("Enter a private IPv4 address with http:// or a trusted HTTPS address.");return;
            }
            origin=Uri.parse(url.getScheme()+"://"+url.getAuthority());
            getPreferences(0).edit().putString("host",origin.toString()).apply();
            showEditor();
        });
    }
    private void showEditor(){
        column.removeAllViews();
        editor=new WebView(this);
        column.addView(editor,new LinearLayout.LayoutParams(-1,-1));
        WebSettings settings=editor.getSettings();
        settings.setJavaScriptEnabled(true);settings.setDomStorageEnabled(true);
        settings.setAllowFileAccess(false);settings.setAllowContentAccess(false);
        settings.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);
        editor.setWebViewClient(new WebViewClient(){
            public boolean shouldOverrideUrlLoading(WebView v,WebResourceRequest request){
                return !allowed(request.getUrl());
            }
        });
        editor.setWebChromeClient(new WebChromeClient(){
            public boolean onShowFileChooser(WebView v,ValueCallback<Uri[]> callback,FileChooserParams params){
                if(pending!=null)pending.onReceiveValue(null);
                pending=callback;
                Intent chooser=new Intent(Intent.ACTION_OPEN_DOCUMENT).setType("*/*");
                chooser.addCategory(Intent.CATEGORY_OPENABLE);
                chooser.putExtra(Intent.EXTRA_ALLOW_MULTIPLE,true);
                startActivityForResult(chooser,22);return true;
            }
        });
        editor.setDownloadListener((url,agent,disposition,type,length)->{
            Uri u=Uri.parse(url);
            if(!allowed(u)||!u.getPath().startsWith("/out/"))return;
            String file=u.getLastPathSegment();
            if(file==null||file.contains("/")||file.contains("\\"))return;
            DownloadManager.Request job=new DownloadManager.Request(u);
            String cookie=CookieManager.getInstance().getCookie(url);
            if(cookie!=null)job.addRequestHeader("Cookie",cookie);
            job.setDestinationInExternalPublicDir(Environment.DIRECTORY_DOWNLOADS,file);
            job.setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED);
            ((DownloadManager)getSystemService(DOWNLOAD_SERVICE)).enqueue(job);
            Toast.makeText(this,"Downloading "+file,Toast.LENGTH_SHORT).show();
        });
        editor.loadUrl(origin.toString()+"/");
    }
    protected void onActivityResult(int code,int result,Intent data){
        super.onActivityResult(code,result,data);
        if(code!=22||pending==null)return;
        Uri[] files=null;
        if(result==RESULT_OK&&data!=null){
            ClipData list=data.getClipData();
            if(list!=null){
                files=new Uri[list.getItemCount()];
                for(int i=0;i<files.length;i++)files[i]=list.getItemAt(i).getUri();
            }else if(data.getData()!=null)files=new Uri[]{data.getData()};
        }
        pending.onReceiveValue(files);pending=null;
    }
    public void onBackPressed(){
        if(editor!=null)connect();else super.onBackPressed();
    }
}
